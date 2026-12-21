/**
 * Headless Screw Axis Lab replay wiring (#6393, partial slice).
 *
 * `analyzeComTwistChecked` already returns the pointwise COM-frame twist and
 * `screwAxisKernel.ts` carries no swept-path construction yet — its frozen
 * counterpart is the Python `fixed_screw_point_path`, and the Lab panel mirror
 * ships with the UI step, which is deferred pending visual acceptance. This
 * module provides the web mirror of the frozen-screw construction together with
 * the wiring from the pointwise result to the frozen path plus readout, so the
 * shared fixture `__fixtures__/screw_axis_replay_v1.json` pins both languages
 * before any GUI consumes them.
 *
 * Frame and meaning are inherited from the Python kernel unchanged: the frozen
 * screw is one twist held constant in the COM frame, its point path is the
 * helix `q + Rot(axis_hat, theta)(p0 - q) + h*theta*axis_hat`, and a twist
 * without rotation carries no swept path (the record reports `null` instead of
 * forcing the helix entry point to raise). No number here is a measurement.
 */
import type { Vec3 } from "./screwAnalysis";
import {
  analyzeComTwistChecked,
  type ComTwistResultTs,
  type ScrewThresholdConfigTs,
} from "./screwAxisKernel";

const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
const norm = (a: Vec3): number => Math.hypot(a[0], a[1], a[2]);
const canon = (x: number): number => (x === 0 ? 0 : x);
const canonVec = (v: readonly number[]): Vec3 => [canon(v[0]), canon(v[1]), canon(v[2])];

/** Python `AXIS_UNIT_ATOL`: how far `axisHat` may sit from unit length. */
const AXIS_UNIT_ATOL = 1e-12;

function requireFiniteScalar(name: string, value: unknown): number {
  if (typeof value !== "number" || Number.isNaN(value) || !Number.isFinite(value)) {
    throw new RangeError(`${name} must be a finite number`);
  }
  return canon(value);
}

/** Refuse a direction that is not unit length (Python `_require_unit_direction`, `AXIS_UNIT_ATOL`). */
function requireUnitDirection(axis: readonly number[]): Vec3 {
  const scale = requireFiniteVec3("twist.axisHat", axis);
  const length = norm(scale);
  // Written as a positive test so a NaN length (a non-finite component) is refused
  // rather than slipping through a `>` comparison.
  if (!(Math.abs(length - 1) <= AXIS_UNIT_ATOL)) {
    throw new RangeError("twist.axisHat must be unit length");
  }
  return scale;
}

function requireFiniteVec3(name: string, value: readonly number[]): Vec3 {
  if (!Array.isArray(value) || value.length !== 3) {
    throw new RangeError(`${name} must be a 3-vector`);
  }
  return [
    requireFiniteScalar(`${name}[0]`, value[0]),
    requireFiniteScalar(`${name}[1]`, value[1]),
    requireFiniteScalar(`${name}[2]`, value[2]),
  ];
}

/** Reference radius: the axis-aligned seed least parallel to `axis` (Python `_unit_perpendicular`). */
function unitPerpendicular(axis: Vec3): Vec3 {
  const unit = requireUnitDirection(axis);
  const seeds: Vec3[] = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  let best = seeds[0];
  let bestAbs = Math.abs(dot(unit, seeds[0]));
  for (const seed of seeds.slice(1)) {
    const value = Math.abs(dot(unit, seed));
    if (value < bestAbs) {
      best = seed;
      bestAbs = value;
    }
  }
  const raw = cross(unit, best);
  const scale = norm(raw);
  return [raw[0] / scale, raw[1] / scale, raw[2] / scale];
}

/**
 * Web mirror of Python `fixed_screw_point_path`: positions of a material point
 * under one screw held constant, in closed form. The twist normally arrives from
 * `analyzeComTwistChecked`, so its direction is unit and its offset is the
 * perpendicular it reports; a caller-built twist whose direction is not unit
 * length is refused instead of renormalised, because renormalising would silently
 * change the rise per radian.
 */
export function fixedScrewPointPath(
  twist: ComTwistResultTs,
  tracerRadiusM: number,
  anglesRad: readonly number[],
): Vec3[] {
  const radius = requireFiniteScalar("tracer_radius_m", tracerRadiusM);
  if (radius < 0) throw new RangeError("tracer_radius_m must be >= 0");
  if (!Array.isArray(anglesRad) || anglesRad.some((a) => typeof a !== "number" || !Number.isFinite(a))) {
    throw new RangeError("angles_rad must be finite numbers");
  }
  const pitch = twist.pitchMPerRad;
  if (pitch === null) {
    throw new RangeError("a swept-angle path needs a screw twist");
  }
  const axis = twist.axisHat;
  const origin = twist.offsetFromComM;
  const e1 = unitPerpendicular(axis);
  const e2 = cross(axis, e1);
  const positions = anglesRad.map((rawTheta) => {
    const theta = canon(rawTheta);
    const cosT = Math.cos(theta);
    const sinT = Math.sin(theta);
    return canonVec([
      origin[0] + radius * (cosT * e1[0] + sinT * e2[0]) + pitch * theta * axis[0],
      origin[1] + radius * (cosT * e1[1] + sinT * e2[1]) + pitch * theta * axis[1],
      origin[2] + radius * (cosT * e1[2] + sinT * e2[2]) + pitch * theta * axis[2],
    ]);
  });
  // Python `_require_finite_outputs`: a non-finite position is refused rather than
  // handed to a consumer that will draw it.
  if (positions.some((point) => point.some((value) => !Number.isFinite(value)))) {
    throw new RangeError("screw path positions must be finite");
  }
  return positions;
}

/** One pointwise twist wired to its frozen path and the readout the lab shows. */
export interface ScrewReplayRecordTs {
  kind: ComTwistResultTs["kind"];
  referenceLabel: ComTwistResultTs["referenceLabel"];
  pitchMPerRad: number | null;
  leadMPerTurn: number | null;
  pitchUnit: ComTwistResultTs["pitchUnit"];
  leadUnit: ComTwistResultTs["leadUnit"];
  axisHat: Vec3;
  offsetFromComM: Vec3;
  offsetDM: number;
  vParallelMps: Vec3;
  axisTranslationVPerpMps: Vec3;
  fixedAxode: ComTwistResultTs["fixedAxode"];
  movingAxode: ComTwistResultTs["movingAxode"];
  movingAxodeRadiusM: number;
  bodyPointCurve: string;
  /** Helix positions for a screw; `null` for a twist that sweeps no angle. */
  pathPositionsM: Vec3[] | null;
}

/**
 * Wire the existing pointwise COM-frame result to a frozen screw path plus
 * readout. Inputs are validated even when the kind carries no path, so a bad
 * replay fails closed whatever the twist turns out to be.
 */
export function frozenScrewReplay(
  omegaRadS: Vec3,
  vCmMps: Vec3,
  tracerRadiusM: number,
  anglesRad: readonly number[],
  thresholds: ScrewThresholdConfigTs = {
    lengthScaleM: 1,
    epsOmegaAbs: 1e-9,
    epsVAbs: 1e-9,
    epsRel: 1e-9,
  },
): ScrewReplayRecordTs {
  const twist = analyzeComTwistChecked(omegaRadS, vCmMps, thresholds);
  const radius = requireFiniteScalar("tracer_radius_m", tracerRadiusM);
  if (radius < 0) throw new RangeError("tracer_radius_m must be >= 0");
  if (!Array.isArray(anglesRad) || anglesRad.some((a) => typeof a !== "number" || !Number.isFinite(a))) {
    throw new RangeError("angles_rad must be finite numbers");
  }
  const path =
    twist.kind === "screw" ? fixedScrewPointPath(twist, radius, anglesRad) : null;
  return {
    kind: twist.kind,
    referenceLabel: twist.referenceLabel,
    pitchMPerRad: twist.pitchMPerRad,
    leadMPerTurn: twist.leadMPerTurn,
    pitchUnit: twist.pitchUnit,
    leadUnit: twist.leadUnit,
    axisHat: twist.axisHat,
    offsetFromComM: twist.offsetFromComM,
    offsetDM: twist.offsetDM,
    vParallelMps: twist.vParallelMps,
    axisTranslationVPerpMps: twist.axisTranslationVPerpMps,
    fixedAxode: twist.fixedAxode,
    movingAxode: twist.movingAxode,
    movingAxodeRadiusM: twist.movingAxodeRadiusM,
    bodyPointCurve: twist.bodyPointCurve,
    pathPositionsM: path,
  };
}
