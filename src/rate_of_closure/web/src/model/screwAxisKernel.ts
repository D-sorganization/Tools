/**
 * Screw Axis Lab pure math kernel (#6393, epic #6391).
 *
 * Renderer-free functions that bring the web screw analysis up to the Python
 * reference `rate_of_closure.simulation.screw_analysis`, closing the
 * divergences recorded by the #6392 convention audit:
 *
 * 1. endpoint joint derivatives are second-order one-sided (numpy
 *    `gradient(edge_order=2)`), not first-order secants;
 * 2. interior derivatives on non-uniform samples use the spacing-weighted
 *    central difference, not an unweighted secant;
 * 3. non-finite times or joint positions are rejected, never propagated as NaN;
 * 4. duplicate joint IDs are rejected;
 * 5. blank projection names are rejected;
 * 6. a finite screw whose orbital + axial split does not reconstruct the
 *    reference velocity within 1e-9 m/s throws instead of being reported;
 * 7. a joint sample index must be an in-range integer, not silently rounded
 *    and clamped.
 *
 * Twist decomposition and glyph geometry reuse `screwAnalysis.ts`, which the
 * shared golden fixture already holds in parity with Python.
 */

import {
  analyzeTwist,
  buildScrewGlyph,
  projectMotion,
  type MotionProjectionTs,
  type ScrewGlyphTs,
  type ScrewMotionTs,
  type Twist6,
  type Vec3,
} from "./screwAnalysis";

export const RECONSTRUCTION_TOLERANCE_MPS = 1e-9;
const EPSILON = 1e-10;
const MIN_NORMAL = 2 ** -1022; // Smallest normal IEEE 754 binary64 value.

export interface JointMotionSeriesTs {
  jointIds: string[];
  /** `[sample][joint]` relative angular velocity, rad/s. */
  angularVelocityRadS: Vec3[][];
  /** `[sample][joint]` contribution to the endpoint velocity, m/s. */
  contributionVelocityMps: Vec3[][];
  endpointVelocityMps: Vec3[];
  reconstructionResidualMps: number[];
}

const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const norm = (a: Vec3): number => Math.hypot(a[0], a[1], a[2]);
const combine = (terms: ReadonlyArray<readonly [number, Vec3]>): Vec3 => {
  const out: Vec3 = [0, 0, 0];
  for (const [weight, value] of terms) {
    out[0] += weight * value[0];
    out[1] += weight * value[1];
    out[2] += weight * value[2];
  }
  return out;
};

const isFiniteNumber = (v: unknown): boolean =>
  typeof v === "number" && Number.isFinite(v);

const isFiniteVec3 = (point: unknown): point is readonly number[] =>
  Array.isArray(point) &&
  point.length === 3 &&
  isFiniteNumber(point[0]) &&
  isFiniteNumber(point[1]) &&
  isFiniteNumber(point[2]);

function requireFiniteVectors(vectors: readonly (readonly number[])[], name: string): void {
  const message = `${name} must be finite three-vectors`;
  if (!Array.isArray(vectors)) throw new RangeError(message);
  // Array.every skips holes, which would also escape the derivative map.
  for (const vector of vectors) if (!isFiniteVec3(vector)) throw new RangeError(message);
}

function validateTimes(times: readonly number[]): void {
  if (times.length < 3) throw new RangeError("times must contain >= 3 samples");
  if (times.some((t) => !isFiniteNumber(t))) throw new RangeError("times must be finite");
  for (let i = 1; i < times.length; i += 1) {
    if (!(times[i] > times[i - 1])) throw new RangeError("times must be strictly increasing");
  }
}

/** Second-order derivative of `values` over `times`, as numpy `gradient(edge_order=2)`. */
export function gradient(values: readonly Vec3[], times: readonly number[]): Vec3[] {
  validateTimes(times);
  const n = times.length;
  if (values.length !== n) throw new RangeError("gradient needs one value per time sample");
  requireFiniteVectors(values, "gradient values");
  // Differentiate the same interpolating quadratic using adjacent secants.
  // Products of three time intervals can overflow even for unit velocity.
  const intervals = times.slice(1).map((time, i) => time - times[i]);
  if (!intervals.every(Number.isFinite)) throw new RangeError("time intervals must be finite");
  const slopes = intervals.map((step, i): Vec3 => {
    const delta = sub(values[i + 1], values[i]);
    return [delta[0] / step, delta[1] / step, delta[2] / step];
  });
  const derivative = times.map((_, i) => {
    const left = Math.min(Math.max(i - 1, 0), n - 3);
    const first = intervals[left];
    const second = intervals[left + 1];
    const span = first + second;
    if (!Number.isFinite(span)) throw new RangeError("derivative span must be finite");
    const firstFraction = first / span;
    const secondFraction = second / span;
    if (firstFraction === 0 || secondFraction === 0) {
      throw new RangeError("derivative weight underflow");
    }
    const before = slopes[left];
    const after = slopes[left + 1];
    if (i === 0) return combine([[1 + firstFraction, before], [-firstFraction, after]]);
    if (i === n - 1) return combine([[-secondFraction, before], [1 + secondFraction, after]]);
    return combine([[secondFraction, before], [firstFraction, after]]);
  });
  requireFiniteVectors(derivative, "gradient result");
  return derivative;
}

function validateJointInputs(
  times: readonly number[],
  positions: readonly (readonly Vec3[])[],
  jointIds: readonly string[],
): void {
  validateTimes(times);
  if (!Array.isArray(jointIds)) throw new RangeError("joint IDs must be an array");
  for (const id of jointIds) {
    if (typeof id !== "string" || !id.trim()) throw new RangeError("joint IDs must be nonempty strings");
  }
  if (new Set(jointIds).size !== jointIds.length) throw new RangeError("joint IDs must be unique");
  if (positions.length !== times.length) throw new RangeError("one position row per time sample");
  for (const row of positions) {
    if (row.length !== jointIds.length + 1) {
      throw new RangeError("each row needs one more point than joint IDs");
    }
    requireFiniteVectors(row, "joint positions");
  }
}

/** Planar revolute-joint contributions over the whole series, as Python `analyze_joint_motion`. */
export function jointMotionSeries(
  times: readonly number[],
  positions: readonly (readonly Vec3[])[],
  jointIds: readonly string[],
): JointMotionSeriesTs {
  validateJointInputs(times, positions, jointIds);
  const absolute: Vec3[][] = positions.map(() => []);
  for (let j = 0; j < jointIds.length; j += 1) {
    const segments = positions.map((row) => sub(row[j + 1], row[j]));
    const rates = gradient(segments, times);
    segments.forEach((segment, i) => {
      const lengthSquared = dot(segment, segment);
      if (!Number.isFinite(lengthSquared)) {
        throw new RangeError("joint segment length must be finite");
      }
      if (!(lengthSquared > EPSILON)) throw new RangeError("joint segments must be nonzero");
      const omega = cross(segment, rates[i]);
      absolute[i].push([omega[0] / lengthSquared, omega[1] / lengthSquared, omega[2] / lengthSquared]);
    });
  }
  const relative = absolute.map((row) => row.map((omega, j) => (j === 0 ? omega : sub(omega, row[j - 1]))));
  const endpoints = positions.map((row) => row[row.length - 1]);
  const endpointVelocity = gradient(endpoints, times);
  const contributions = relative.map((row, i) =>
    row.map((omega, j) => cross(omega, sub(endpoints[i], positions[i][j]))));
  const residual = contributions.map((row, i) =>
    norm(sub(combine(row.map((c) => [1, c] as const)), endpointVelocity[i])));
  relative.forEach((row) => requireFiniteVectors(row, "joint angular velocity"));
  contributions.forEach((row) => requireFiniteVectors(row, "joint contribution velocity"));
  if (!residual.every((r) => Number.isFinite(r))) {
    throw new RangeError("joint reconstruction residual must be finite");
  }
  return {
    jointIds: [...jointIds],
    angularVelocityRadS: relative,
    contributionVelocityMps: contributions,
    endpointVelocityMps: endpointVelocity,
    reconstructionResidualMps: residual,
  };
}

/** Validate a sample index against a series length. */
export function requireSampleIndex(index: number, length: number): number {
  if (!isFiniteNumber(index) || !Number.isInteger(index) || index < 0 || index >= length) {
    throw new RangeError(`sample index must be an integer in [0, ${length - 1}]`);
  }
  return index;
}

/** Samples a second-order derivative needs; the window of `jointMotionAtSample`. */
const DERIVATIVE_STENCIL = 3;

export interface JointMotionSampleTs {
  /** `[joint]` relative angular velocity, rad/s. */
  angularVelocityRadS: Vec3[];
  /** `[joint]` contribution to the endpoint velocity, m/s. */
  contributionVelocityMps: Vec3[];
  reconstructionResidualMps: number;
}

/**
 * One sample of `jointMotionSeries`, evaluated on its derivative stencil only.
 *
 * Playback asks for one instant per frame, so the whole series is not rebuilt.
 * The stencil is centred inside the series and one-sided at its ends, which
 * gives the same weights, and so the same result, as the full series. Only
 * samples in the stencil are validated.
 */
export function jointMotionAtSample(
  times: readonly number[],
  positions: readonly (readonly Vec3[])[],
  jointIds: readonly string[],
  index: number,
): JointMotionSampleTs {
  if (times.length < DERIVATIVE_STENCIL) throw new RangeError("times must contain >= 3 samples");
  if (positions.length !== times.length) throw new RangeError("one position row per time sample");
  requireSampleIndex(index, times.length);
  const start = Math.max(0, Math.min(index - 1, times.length - DERIVATIVE_STENCIL));
  const end = start + DERIVATIVE_STENCIL;
  const series = jointMotionSeries(times.slice(start, end), positions.slice(start, end), jointIds);
  return {
    angularVelocityRadS: series.angularVelocityRadS[index - start],
    contributionVelocityMps: series.contributionVelocityMps[index - start],
    reconstructionResidualMps: series.reconstructionResidualMps[index - start],
  };
}

function requireFiniteMotion(motion: ScrewMotionTs): void {
  const vectors = [
    motion.referencePointM,
    motion.referenceVelocityMps,
    motion.angularVelocityRadS,
    motion.axisDirection,
    motion.orbitalVelocityMps,
    motion.axialVelocityMps,
    ...(motion.axisPointM === null ? [] : [motion.axisPointM]),
  ];
  const scalars = [
    motion.angularRateRadS,
    motion.axialSpeedMps,
    motion.reconstructionResidualMps,
    ...(motion.pitchMPerRad === null ? [] : [motion.pitchMPerRad]),
    ...(motion.radiusM === null ? [] : [motion.radiusM]),
  ];
  if (!vectors.every(isFiniteVec3) || !scalars.every((v) => Number.isFinite(v))) {
    throw new RangeError("screw decomposition must be finite (twist magnitude overflows float64)");
  }
}

/** `analyzeTwist` plus the Python reconstruction postcondition, failing closed on NaN. */
export function analyzeTwistChecked(twist: Twist6, referencePointM: Vec3): ScrewMotionTs {
  const twistOk =
    Array.isArray(twist) &&
    twist.length === 6 &&
    [0, 1, 2, 3, 4, 5].every((i) => isFiniteNumber(twist[i]));
  if (!twistOk || !isFiniteVec3(referencePointM)) {
    throw new RangeError("twist and reference point must be finite number vectors");
  }
  const motion = analyzeTwist(twist, referencePointM);
  requireFiniteMotion(motion);
  if (!(motion.reconstructionResidualMps <= RECONSTRUCTION_TOLERANCE_MPS)) {
    throw new RangeError(
      `screw components must reconstruct velocity (residual ${motion.reconstructionResidualMps})`,
    );
  }
  return motion;
}

/** `projectMotion` that rejects blank direction names, as Python does. */
export function projectMotionChecked(
  motion: ScrewMotionTs,
  directions?: Record<string, Vec3>,
): Record<string, MotionProjectionTs> {
  if (directions && Object.keys(directions).some((name) => name.trim() === "")) {
    throw new RangeError("projection names must be nonempty");
  }
  return projectMotion(motion, directions);
}

export interface ScrewAxisLabReadout {
  motion: ScrewMotionTs;
  projections: Record<string, MotionProjectionTs>;
  glyph: ScrewGlyphTs | null;
}

export interface ScrewThresholdConfigTs { lengthScaleM: number; epsOmegaAbs: number; epsVAbs: number; epsRel: number; }
export type ComTwistKindTs = "screw" | "pure-translation" | "at-rest";
export interface ComTwistResultTs {
  kind: ComTwistKindTs; axisHat: Vec3; pitchMPerRad: number | null; leadMPerTurn: number | null;
  pitchUnit: "m/rad"; leadUnit: "m/turn"; referenceLabel: "from the COM"; offsetFromComM: Vec3;
  offsetDM: number; vParallelMps: Vec3; axisTranslationVPerpMps: Vec3; fixedAxode: "planar";
  movingAxode: "cylindrical"; movingAxodeRadiusM: number; bodyPointCurve: string;
}

const canon = (x: number): number => (x === 0 ? 0 : x);
const canonVec = (v: readonly number[]): Vec3 => [canon(v[0]), canon(v[1]), canon(v[2])];

/** Iterative cycle/depth guard for fixture payloads (cf. Python reference). */
export function assertAcyclicPayload(payload: unknown, maxDepth = 16): void {
  if (typeof maxDepth !== "number" || !Number.isInteger(maxDepth) || maxDepth < 0) {
    throw new RangeError("invalid maxDepth: must be a non-negative integer");
  }
  const ancestors = new Set<object>();
  const stack: Array<[unknown, number, boolean]> = [[payload, 0, false]];
  while (stack.length > 0) {
    const [node, depth, exiting] = stack.pop() as [unknown, number, boolean];
    if (exiting) { ancestors.delete(node as object); continue; }
    if (depth > maxDepth) throw new RangeError("MAX_DEPTH_EXCEEDED: fixture payload too deep");
    if (node === null || typeof node !== "object") continue;
    if (ancestors.has(node)) throw new RangeError("CYCLIC_PAYLOAD: cyclic fixture payload");
    ancestors.add(node); stack.push([node, depth, true]);
    const children: unknown[] = Array.isArray(node) ? node : Object.values(node as Record<string, unknown>);
    for (let i = children.length - 1; i >= 0; i -= 1) stack.push([children[i], depth + 1, false]);
  }
}

export const DEFAULT_SCREW_THRESHOLDS: ScrewThresholdConfigTs = { lengthScaleM: 1, epsOmegaAbs: 1e-9, epsVAbs: 1e-9, epsRel: 1e-9 };

/**
 * Effective thresholds for one twist at one scale, the numbers the state test uses.
 *
 * Split out so the Lab can show the boundary it actually applied instead of
 * restating the formula in the UI.
 */
export function resolveScrewThresholds(omegaRadS: Vec3, vCmMps: Vec3, thresholds: ScrewThresholdConfigTs = DEFAULT_SCREW_THRESHOLDS): { epsOmegaRadS: number; epsVMps: number } {
  if (!isFiniteVec3(omegaRadS) || !isFiniteVec3(vCmMps)) throw new RangeError("COM twist vectors must be finite numbers");
  if (thresholds === null || typeof thresholds !== "object" || Array.isArray(thresholds)) {
    throw new RangeError("invalid screw threshold config");
  }
  const { lengthScaleM, epsOmegaAbs, epsVAbs, epsRel } = thresholds;
  if (![lengthScaleM, epsOmegaAbs, epsVAbs, epsRel].every(isFiniteNumber) || !(lengthScaleM > 0) || !(epsOmegaAbs > 0) || !(epsVAbs > 0) || epsRel < 0 || epsRel >= 1) {
    throw new RangeError("invalid screw threshold config");
  }
  const speed = norm(vCmMps);
  const spin = norm(omegaRadS);
  if (!Number.isFinite(speed) || !Number.isFinite(spin)) throw new RangeError("twist magnitude overflows float64");
  // Apply the dimensionless tolerance last if it loses precision before scaling.
  let angular = (epsRel * speed) / lengthScaleM;
  let linear = epsRel * lengthScaleM * spin;
  if (epsRel * speed < MIN_NORMAL && lengthScaleM < 1) {
    const rate = speed / lengthScaleM;
    angular = Number.isFinite(rate) ? epsRel * rate : (epsRel / lengthScaleM) * speed;
  }
  if (epsRel * lengthScaleM < MIN_NORMAL && spin > 1) {
    const velocity = lengthScaleM * spin;
    linear = Number.isFinite(velocity) ? epsRel * velocity : (epsRel * spin) * lengthScaleM;
  }
  const epsOmegaRadS = Math.max(epsOmegaAbs, angular);
  const epsVMps = Math.max(epsVAbs, linear);
  if (!Number.isFinite(epsOmegaRadS) || !Number.isFinite(epsVMps)) throw new RangeError("screw thresholds overflow float64");
  return { epsOmegaRadS, epsVMps };
}

/** Scale-aware 3-state COM twist decomposition (pitch m/rad vs lead m/turn). */
export function analyzeComTwistChecked(omegaRadS: Vec3, vCmMps: Vec3, thresholds: ScrewThresholdConfigTs = DEFAULT_SCREW_THRESHOLDS): ComTwistResultTs {
  const { epsOmegaRadS: epsOmega, epsVMps: epsV } = resolveScrewThresholds(omegaRadS, vCmMps, thresholds);
  const wNorm = norm(omegaRadS); const vNorm = norm(vCmMps);
  const zero: Vec3 = [0, 0, 0];
  const base = { pitchUnit: "m/rad" as const, leadUnit: "m/turn" as const, referenceLabel: "from the COM" as const, fixedAxode: "planar" as const, movingAxode: "cylindrical" as const };
  if (wNorm > epsOmega) {
    const axisHat = canonVec(omegaRadS.map((c) => c / wNorm));
    const h = dot(axisHat, vCmMps) / wNorm;
    const rPerp = canonVec(cross(axisHat, vCmMps).map((c) => c / wNorm));
    const vPar = canonVec([h * omegaRadS[0], h * omegaRadS[1], h * omegaRadS[2]]);
    const vPerp = canonVec(sub(vCmMps, vPar));
    const d = canon(norm(rPerp));
    const lead = canon(2 * Math.PI * h);
    const vPerpNorm = norm(vPerp);
    const outputs = [h, lead, d, vPerpNorm, ...axisHat, ...rPerp, ...vPar, ...vPerp];
    if (!outputs.every((v) => Number.isFinite(v))) throw new RangeError("screw output overflows float64");
    return { ...base, kind: "screw", axisHat, pitchMPerRad: canon(h), leadMPerTurn: lead, offsetFromComM: rPerp, offsetDM: d, vParallelMps: vPar, axisTranslationVPerpMps: vPerp, movingAxodeRadiusM: d, bodyPointCurve: d > 0 && vPerpNorm > epsV ? "3d-trochoid" : "helix" };
  }
  if (vNorm > epsV) {
    return { ...base, kind: "pure-translation", axisHat: canonVec(vCmMps.map((c) => c / vNorm)), pitchMPerRad: null, leadMPerTurn: null, offsetFromComM: zero, offsetDM: 0, vParallelMps: zero, axisTranslationVPerpMps: canonVec(vCmMps), movingAxodeRadiusM: 0, bodyPointCurve: "straight-line" };
  }
  return { ...base, kind: "at-rest", axisHat: zero, pitchMPerRad: null, leadMPerTurn: null, offsetFromComM: zero, offsetDM: 0, vParallelMps: zero, axisTranslationVPerpMps: zero, movingAxodeRadiusM: 0, bodyPointCurve: "point" };
}

/** Everything the v1 lab panel shows for one twist at one reference point. */
export function screwAxisLabReadout(
  twist: Twist6,
  referencePointM: Vec3,
  sceneExtentM: number,
): ScrewAxisLabReadout {
  const motion = analyzeTwistChecked(twist, referencePointM);
  return {
    motion,
    projections: projectMotionChecked(motion),
    glyph: buildScrewGlyph(motion, sceneExtentM),
  };
}
