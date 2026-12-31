/**
 * Plane Tilts Lab Phase 2b (#6387, parent #6383, Panel th_bba5775c13e7):
 * a ballistic flight tracer for a tilted spin axis and the bounded 1-D
 * Auto-Center solver that picks the spin-axis tilt cancelling the start
 * line. Physics is the shared Waterloo/Penner kernel behind
 * `simulateFlightWithOptions`; nothing here re-implements aerodynamics.
 *
 * Flight frame: x downrange, y lateral, z up. A positive spin-axis tilt
 * curves the ball toward +y, the same side as a positive azimuth.
 */

import { binaryUnits, roundedUnitRatio } from "./compensatedGeometry";
import type { Launch } from "./flight";
import { integrateFlightTrajectory } from "./flightIntegrator";

const RAD_S_TO_RPM = 60 / (2 * Math.PI);
const HALF_PI = Math.PI / 2;
const MAX_BALL_SPEED_MPS = 150;
const MAX_STEP_S = 0.05;
const MAX_TIME_CEILING_S = 30;
const DEFAULT_STEP_S = 0.001;
const DEFAULT_MAX_TIME_S = 10;
const SAMPLE_EVERY_STEPS = 10;
// The legacy gap interpolator requires positive separation at launch for
// flat and descending shots. Upward shots return to the actual z = 0 plane.
const GROUND_SNAP_M = 1e-9;
const groundGapM = (position: readonly number[]): number => position[2] + GROUND_SNAP_M;
const MAX_ITERATIONS_CEILING = 100;
const DEFAULT_MAX_ITERATIONS = 50;
const MAX_RESIDUAL_TOL_M = 1e-3;
const DEFAULT_RESIDUAL_TOL_M = 1e-6;

export interface BallisticLaunchInput {
  readonly ballSpeedMps: number;
  readonly launchAngleRad: number;
  readonly azimuthRad: number;
  readonly spinRadS: number;
  readonly spinAxisTiltRad: number;
  readonly stepS?: number;
  readonly maxTimeS?: number;
}

export interface TracePoint {
  readonly tS: number;
  readonly xM: number;
  readonly yM: number;
  readonly zM: number;
}

export interface BallisticTrace {
  readonly points: readonly TracePoint[];
  readonly endpoint: TracePoint;
  /** False when `maxTimeS` elapsed before the ball reached the ground. */
  readonly landed: boolean;
}

function requireInRange(value: number, label: string, min: number, max: number): void {
  if (!Number.isFinite(value) || value < min || value > max) {
    throw new RangeError(`${label} must be finite and within [${min}, ${max}]`);
  }
}

function validateLaunchInput(input: BallisticLaunchInput, stepS: number, maxTimeS: number): void {
  requireInRange(input.ballSpeedMps, "ballSpeedMps", Number.MIN_VALUE, MAX_BALL_SPEED_MPS);
  requireInRange(Math.abs(input.launchAngleRad), "|launchAngleRad|", 0, HALF_PI);
  if (Math.abs(input.launchAngleRad) === HALF_PI) {
    throw new RangeError("launchAngleRad must be strictly inside (-pi/2, pi/2)");
  }
  requireInRange(input.azimuthRad, "azimuthRad", -Math.PI, Math.PI);
  requireInRange(input.spinRadS, "spinRadS", 0, Number.MAX_VALUE);
  requireInRange(input.spinAxisTiltRad, "spinAxisTiltRad", -HALF_PI, HALF_PI);
  requireInRange(stepS, "stepS", Number.MIN_VALUE, MAX_STEP_S);
  requireInRange(maxTimeS, "maxTimeS", stepS, MAX_TIME_CEILING_S);
}

/** Backspin axis [0, -1, 0] rolled about downrange x by the tilt. */
function tiltedLaunch(input: BallisticLaunchInput): Launch {
  const tilt = input.spinAxisTiltRad;
  return {
    ballSpeedMps: input.ballSpeedMps,
    launchAngleRad: input.launchAngleRad,
    azimuthRad: input.azimuthRad,
    spinRpm: input.spinRadS * RAD_S_TO_RPM,
    spinAxis: [0, -Math.cos(tilt), Math.sin(tilt)],
  };
}

/**
 * `+ 0` folds -0 into 0 so serialized traces never carry signed zeros. Any
 * negative overshoot allowed by the offset gap is clipped at the ground.
 * Positive heights must survive even when smaller than the gap offset.
 */
function tracePoint(tS: number, position: readonly number[]): TracePoint {
  return Object.freeze({
    tS: tS + 0,
    xM: position[0] + 0,
    yM: position[1] + 0,
    zM: Math.max(0, position[2]),
  });
}

/**
 * Trace a launch with a tilted spin axis down to the ground plane.
 *
 * @pre 0 < ballSpeedMps <= 150; |launchAngleRad| < pi/2; |azimuthRad| <= pi;
 *   spinRadS >= 0; |spinAxisTiltRad| <= pi/2; 0 < stepS <= 0.05;
 *   stepS <= maxTimeS <= 30. All finite. Only undefined selects a default.
 * @post points.length >= 2 with strictly increasing tS and finite
 *   coordinates; every zM >= 0. Only a resolved ground crossing
 *   sets landed, and its endpoint has zM === 0.
 */
export function traceBallisticFlight(input: BallisticLaunchInput): BallisticTrace {
  const { stepS = DEFAULT_STEP_S, maxTimeS = DEFAULT_MAX_TIME_S } = input;
  validateLaunchInput(input, stepS, maxTimeS);
  const options = { maxTimeS, stepS, sampleEvery: SAMPLE_EVERY_STEPS };
  const launch = tiltedLaunch(input);
  const flight = input.launchAngleRad > 0
    ? integrateFlightTrajectory(launch, options, "risingLaunch")
    : integrateFlightTrajectory(launch, { ...options, terminalGapM: groundGapM });
  const lastIndex = flight.trajectory.length - 1;
  const landed = flight.terminalContact;
  const points = Object.freeze(
    flight.trajectory.map((sample) => tracePoint(sample.time, sample.position)),
  );
  return Object.freeze({ points, endpoint: points[lastIndex], landed });
}

export type AutoCenterErrorCode =
  | "AUTO_CENTER_UNBRACKETED" | "AUTO_CENTER_NOT_CONVERGED" | "AUTO_CENTER_NO_LANDING";

/** Fail-closed solver outcome; never an unconverged tilt. */
export class AutoCenterError extends RangeError {
  readonly code: AutoCenterErrorCode;

  constructor(code: AutoCenterErrorCode, message: string) {
    super(`${code}: ${message}`);
    this.name = "AutoCenterError";
    this.code = code;
  }
}

export interface AutoCenterRequest {
  /** Launch to centre; any `spinAxisTiltRad` on it is ignored. */
  readonly launch: Omit<BallisticLaunchInput, "spinAxisTiltRad">;
  readonly tiltBracketRad: readonly [number, number];
  readonly targetLateralM?: number;
  readonly maxIterations?: number;
  readonly residualTolM?: number;
}

export interface AutoCenterResult {
  readonly converged: true;
  readonly optimalTiltRad: number;
  /** Landing y at the optimal tilt (not the residual against the target). */
  readonly lateralDispersionM: number;
  /** Interior evaluations after the two bracket endpoints (0 = endpoint root). */
  readonly iterations: number;
}

interface Sample {
  readonly tilt: number;
  readonly landingM: number;
  readonly residual: number;
}

/** A rounded tie can conceal a landing just outside the inclusive bound. */
function withinTolerance(landing: number, target: number, tolerance: number): boolean {
  const distance = Math.abs(landing - target);
  if (distance !== tolerance) return distance < tolerance;
  const delta = binaryUnits(landing) - binaryUnits(target);
  const limit = binaryUnits(tolerance);
  return -limit <= delta && delta <= limit;
}

function checkedOptions(request: AutoCenterRequest) {
  const {
    maxIterations = DEFAULT_MAX_ITERATIONS,
    residualTolM: tol = DEFAULT_RESIDUAL_TOL_M,
    targetLateralM: target = 0,
  } = request;
  if (!Array.isArray(request.tiltBracketRad) || request.tiltBracketRad.length !== 2) {
    throw new RangeError("tiltBracketRad must contain exactly two endpoints");
  }
  const [low, high] = request.tiltBracketRad;
  requireInRange(low, "tiltBracketRad[0]", -HALF_PI, HALF_PI);
  requireInRange(high, "tiltBracketRad[1]", -HALF_PI, HALF_PI);
  if (!(low < high)) throw new RangeError("tiltBracketRad must be strictly increasing");
  if (!Number.isInteger(maxIterations)) throw new RangeError("maxIterations must be an integer");
  requireInRange(maxIterations, "maxIterations", 1, MAX_ITERATIONS_CEILING);
  requireInRange(tol, "residualTolM", Number.MIN_VALUE, MAX_RESIDUAL_TOL_M);
  requireInRange(target, "targetLateralM", -Number.MAX_VALUE, Number.MAX_VALUE);
  return { maxIterations, tol, target };
}

function secantTilt(low: Sample, high: Sample): number {
  // Both products are in squared binary64 units. Divide by the weight
  // difference before rounding so cancellation cannot displace the probe.
  const left = binaryUnits(low.residual);
  const right = binaryUnits(high.residual);
  const numerator = binaryUnits(low.tilt) * right - binaryUnits(high.tilt) * left;
  const tilt = roundedUnitRatio(numerator, right - left);
  if (!(low.tilt <= tilt && tilt <= high.tilt)) {
    throw new AutoCenterError("AUTO_CENTER_NOT_CONVERGED", "secant left the bracket");
  }
  return tilt;
}

function result(sample: Sample, iterations: number): AutoCenterResult {
  return Object.freeze({
    converged: true,
    optimalTiltRad: sample.tilt + 0,
    lateralDispersionM: sample.landingM,
    iterations,
  });
}

/**
 * Find the spin-axis tilt whose landing lateral offset equals the target,
 * using Illinois-modified regula falsi on the bracket (always bracketed,
 * deterministic, no RNG).
 *
 * @pre bracket within [-pi/2, pi/2] with low < high; maxIterations an
 *   integer in [1, 100] (default 50); 0 < residualTolM <= 1e-3 (default
 *   1e-6); targetLateralM finite (default 0). Only undefined selects a
 *   default. The landing offset minus the
 *   target changes sign (or vanishes) across the bracket, else throws
 *   AUTO_CENTER_UNBRACKETED. Any trial without ground contact throws
 *   AUTO_CENTER_NO_LANDING before its lateral position can enter the solve.
 * @post optimalTiltRad lies in the bracket and
 *   |lateralDispersionM - targetLateralM| <= residualTolM, else throws
 *   AUTO_CENTER_NOT_CONVERGED.
 */
export function solveAutoCenterTilt(request: AutoCenterRequest): AutoCenterResult {
  const { maxIterations, tol, target } = checkedOptions(request);
  const evaluate = (tilt: number): Sample => {
    const trace = traceBallisticFlight({ ...request.launch, spinAxisTiltRad: tilt });
    if (!trace.landed) {
      throw new AutoCenterError("AUTO_CENTER_NO_LANDING", "flight time limit reached before landing");
    }
    // Subtracting the target can erase a small but real landing offset.
    const landingM = trace.endpoint.yM;
    return { tilt, landingM, residual: landingM - target };
  };
  let low = evaluate(request.tiltBracketRad[0]);
  let high = evaluate(request.tiltBracketRad[1]);
  for (const endpoint of [low, high]) {
    if (withinTolerance(endpoint.landingM, target, tol)) return result(endpoint, 0);
  }
  if (Math.sign(low.residual) === Math.sign(high.residual)) {
    throw new AutoCenterError("AUTO_CENTER_UNBRACKETED", "landing offset does not change sign across the bracket");
  }
  let side = 0;
  for (let iteration = 1; iteration <= maxIterations; iteration += 1) {
    const probe = evaluate(secantTilt(low, high));
    if (withinTolerance(probe.landingM, target, tol)) return result(probe, iteration);
    if (Math.sign(probe.residual) === Math.sign(low.residual)) {
      low = probe;
      if (side === -1) high = { ...high, residual: high.residual / 2 };
      side = -1;
    } else {
      high = probe;
      if (side === 1) low = { ...low, residual: low.residual / 2 };
      side = 1;
    }
  }
  throw new AutoCenterError("AUTO_CENTER_NOT_CONVERGED", `residual above ${tol} m after ${maxIterations} iterations`);
}
