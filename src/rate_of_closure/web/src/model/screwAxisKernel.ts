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
const norm = (a: Vec3): number => Math.sqrt(dot(a, a));
const combine = (terms: ReadonlyArray<readonly [number, Vec3]>): Vec3 => {
  const out: Vec3 = [0, 0, 0];
  for (const [weight, value] of terms) {
    out[0] += weight * value[0];
    out[1] += weight * value[1];
    out[2] += weight * value[2];
  }
  return out;
};

const isFiniteVec3 = (point: readonly number[]): boolean =>
  point.length === 3 && point.every((v) => Number.isFinite(v));

function requireFiniteVectors(vectors: readonly (readonly number[])[], name: string): void {
  if (!vectors.every(isFiniteVec3)) throw new RangeError(`${name} must be finite three-vectors`);
}

function validateTimes(times: readonly number[]): void {
  if (times.length < 3) throw new RangeError("times must contain >= 3 samples");
  if (times.some((t) => !Number.isFinite(t))) throw new RangeError("times must be finite");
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
  const derivative = values.map((value, i) => {
    if (i === 0) {
      const d1 = times[1] - times[0];
      const d2 = times[2] - times[1];
      return combine([
        [-(2 * d1 + d2) / (d1 * (d1 + d2)), value],
        [(d1 + d2) / (d1 * d2), values[1]],
        [-d1 / (d2 * (d1 + d2)), values[2]],
      ]);
    }
    if (i === n - 1) {
      const d1 = times[n - 2] - times[n - 3];
      const d2 = times[n - 1] - times[n - 2];
      return combine([
        [d2 / (d1 * (d1 + d2)), values[n - 3]],
        [-(d1 + d2) / (d1 * d2), values[n - 2]],
        [(2 * d2 + d1) / (d2 * (d1 + d2)), value],
      ]);
    }
    const hs = times[i] - times[i - 1];
    const hd = times[i + 1] - times[i];
    const scale = 1 / (hs * hd * (hd + hs));
    return combine([
      [hs * hs * scale, values[i + 1]],
      [(hd * hd - hs * hs) * scale, value],
      [-hd * hd * scale, values[i - 1]],
    ]);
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
  if (!Number.isInteger(index) || index < 0 || index >= length) {
    throw new RangeError(`sample index must be an integer in [0, ${length - 1}]`);
  }
  return index;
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
