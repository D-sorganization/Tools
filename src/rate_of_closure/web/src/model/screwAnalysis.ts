/** Renderer-neutral instantaneous screw analysis in the app/world frame. */

export type Vec3 = [number, number, number];
export type Twist6 = [number, number, number, number, number, number];
export type MotionKind = "finite" | "translation" | "stationary";

export interface ScrewMotionTs {
  kind: MotionKind;
  referencePointM: Vec3;
  referenceVelocityMps: Vec3;
  angularVelocityRadS: Vec3;
  axisDirection: Vec3;
  axisPointM: Vec3 | null;
  pitchMPerRad: number | null;
  angularRateRadS: number;
  axialSpeedMps: number;
  radiusM: number | null;
  orbitalVelocityMps: Vec3;
  axialVelocityMps: Vec3;
  reconstructionResidualMps: number;
}

export interface MotionProjectionTs {
  direction: Vec3;
  totalMps: number;
  orbitalMps: number;
  axialMps: number;
}

export interface ScrewGlyphTs {
  axisLineM: [Vec3, Vec3];
  helixM: Vec3[];
  radiusLineM: [Vec3, Vec3];
  handedness: 1 | -1;
}

export interface JointMotionAtTs {
  jointIds: string[];
  axisPointsM: Vec3[];
  angularVelocityRadS: Vec3[];
  contributionVelocityMps: Vec3[];
  endpointVelocityMps: Vec3;
  reconstructionResidualMps: number;
}

const EPSILON = 1e-10;
export const RECONSTRUCTION_TOLERANCE_MPS = 1e-9;
const GLYPH_POINTS = 96;

const add = (first: Vec3, second: Vec3): Vec3 => [
  first[0] + second[0], first[1] + second[1], first[2] + second[2],
];
const subtract = (first: Vec3, second: Vec3): Vec3 => [
  first[0] - second[0], first[1] - second[1], first[2] - second[2],
];
const scale = (vector: Vec3, factor: number): Vec3 => [
  vector[0] * factor, vector[1] * factor, vector[2] * factor,
];
// Dividing directly keeps even a single-axis direction exactly unit length.
const divide = (vector: Vec3, magnitude: number): Vec3 => [
  vector[0] / magnitude, vector[1] / magnitude, vector[2] / magnitude,
];
const dot = (first: Vec3, second: Vec3): number =>
  first[0] * second[0] + first[1] * second[1] + first[2] * second[2];
const cross = (first: Vec3, second: Vec3): Vec3 => [
  first[1] * second[2] - first[2] * second[1],
  first[2] * second[0] - first[0] * second[2],
  first[0] * second[1] - first[1] * second[0],
];
// ⚡ Bolt Optimization: Use inline Math.sqrt instead of Math.hypot(...vector) to prevent spread overhead and function call GC pressure
const norm = (vector: Vec3): number => Math.sqrt(vector[0] * vector[0] + vector[1] * vector[1] + vector[2] * vector[2]);

function isFiniteVector(vector: Vec3): boolean {
  // Array.every skips missing coordinates in sparse vectors.
  return vector.length === 3 && Number.isFinite(vector[0]) &&
    Number.isFinite(vector[1]) && Number.isFinite(vector[2]);
}

function finiteVector(vector: Vec3, name: string): void {
  if (!isFiniteVector(vector)) {
    throw new Error(`${name} must be a finite three-vector`);
  }
}

function finiteMotion(
  omega: Vec3,
  velocity: Vec3,
  reference: Vec3,
): ScrewMotionTs {
  const rateSquared = dot(omega, omega);
  const rate = Math.sqrt(rateSquared);
  const pitch = dot(omega, velocity) / rateSquared;
  // Divide directly, as in Python. A rounded reciprocal can move an exact axis.
  const [x, y, z] = cross(omega, velocity);
  const axisPoint = add(reference, [x / rateSquared, y / rateSquared, z / rateSquared]);
  const axial = scale(omega, pitch);
  // Recover the lever arm from the reported point so rounding it away is detectable.
  const arm = subtract(reference, axisPoint);
  const orbital = cross(omega, arm);
  // The arm's norm can overflow even when each coordinate reconstructs exactly.
  const radiusM = Math.hypot(...arm);
  const residual = Math.hypot(...subtract(add(orbital, axial), velocity));
  if (![rate, radiusM, residual].every(Number.isFinite)) {
    throw new RangeError("screw decomposition must be finite");
  }
  if (residual > RECONSTRUCTION_TOLERANCE_MPS) {
    throw new RangeError(`screw components must reconstruct velocity (residual ${residual})`);
  }
  return {
    kind: "finite",
    referencePointM: [...reference],
    referenceVelocityMps: [...velocity],
    angularVelocityRadS: [...omega],
    axisDirection: scale(omega, 1 / rate),
    axisPointM: axisPoint,
    pitchMPerRad: pitch,
    angularRateRadS: rate,
    axialSpeedMps: pitch * rate,
    radiusM,
    orbitalVelocityMps: orbital,
    axialVelocityMps: axial,
    reconstructionResidualMps: residual,
  };
}

/** Decompose [angular velocity, velocity at reference] into screw motion. */
export function analyzeTwist(twist: Twist6, referencePointM: Vec3): ScrewMotionTs {
  // Array.some skips holes, so absent spin could otherwise imply translation.
  const validTwist = Array.isArray(twist) && twist.length === 6 &&
    [0, 1, 2, 3, 4, 5].every((index) => Number.isFinite(twist[index]));
  if (!validTwist) {
    throw new RangeError("twist must be a finite six-vector");
  }
  finiteVector(referencePointM, "referencePointM");
  const omega: Vec3 = [twist[0], twist[1], twist[2]];
  const velocity: Vec3 = [twist[3], twist[4], twist[5]];
  if (norm(omega) > EPSILON) return finiteMotion(omega, velocity, referencePointM);
  // Squaring the components can overflow even for a representable translation.
  const speed = Math.hypot(...velocity);
  if (!Number.isFinite(speed)) throw new RangeError("motion speed must be finite");
  const translating = speed > EPSILON;
  return {
    kind: translating ? "translation" : "stationary",
    referencePointM: [...referencePointM],
    referenceVelocityMps: [...velocity],
    angularVelocityRadS: omega,
    axisDirection: translating ? divide(velocity, speed) : [0, 0, 0],
    axisPointM: null,
    pitchMPerRad: null,
    angularRateRadS: 0,
    axialSpeedMps: translating ? speed : 0,
    radiusM: null,
    orbitalVelocityMps: [0, 0, 0],
    axialVelocityMps: [...velocity],
    reconstructionResidualMps: 0,
  };
}

const DEFAULT_DIRECTIONS = {
  target: [1, 0, 0] as Vec3,
  vertical: [0, 1, 0] as Vec3,
  lateral: [0, 0, 1] as Vec3,
};

function unitDirection(raw: Vec3, name: string): Vec3 {
  finiteVector(raw, name);
  // The raw norm can exceed float64. Leave small vectors at their original scale for the cutoff.
  const divisor = Math.max(1, Math.abs(raw[0]), Math.abs(raw[1]), Math.abs(raw[2]));
  const scaled = divide(raw, divisor);
  const magnitude = Math.hypot(...scaled);
  if (magnitude <= EPSILON) throw new Error(`${name} must be nonzero`);
  return divide(scaled, magnitude);
}

/** Return signed total, orbital, and axial velocity projections. */
export function projectMotion(
  motion: ScrewMotionTs,
  directions: Record<string, Vec3> = DEFAULT_DIRECTIONS,
): Record<string, MotionProjectionTs> {
  return Object.fromEntries(Object.entries(directions).map(([name, rawDirection]) => {
    const direction = unitDirection(rawDirection, `direction[${name}]`);
    const totalMps = dot(motion.referenceVelocityMps, direction);
    const orbitalMps = dot(motion.orbitalVelocityMps, direction);
    const axialMps = dot(motion.axialVelocityMps, direction);
    if (![totalMps, orbitalMps, axialMps].every(Number.isFinite)) {
      throw new RangeError(`projection[${name}] must be finite`);
    }
    return [name, { direction, totalMps, orbitalMps, axialMps }];
  }));
}

function orthogonalBasis(axis: Vec3): [Vec3, Vec3] {
  // ⚡ Bolt Optimization: Use single-pass loop instead of Math.min(...array.map(Math.abs)) to prevent GC pressure
  let minAbs = Infinity;
  let index = 0;
  for (let i = 0; i < axis.length; i++) {
    const absVal = Math.abs(axis[i]);
    if (absVal < minAbs) {
      minAbs = absVal;
      index = i;
    }
  }
  const seeds: Vec3[] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  const firstRaw = cross(axis, seeds[index]);
  const first = scale(firstRaw, 1 / norm(firstRaw));
  return [first, cross(axis, first)];
}

function dominantSign(vector: Vec3): 1 | -1 {
  // ⚡ Bolt Optimization: Use single-pass loop instead of Math.max(...array.map(Math.abs)) to prevent GC pressure
  let maxAbs = -Infinity;
  let index = 0;
  for (let i = 0; i < vector.length; i++) {
    const absVal = Math.abs(vector[i]);
    if (absVal > maxAbs) {
      maxAbs = absVal;
      index = i;
    }
  }
  return vector[index] >= 0 ? 1 : -1;
}

/** Build bounded 3D axis/helix/radius geometry for a finite screw. */
export function buildScrewGlyph(
  motion: ScrewMotionTs,
  sceneExtentM: number,
): ScrewGlyphTs | null {
  if (!Number.isFinite(sceneExtentM) || sceneExtentM <= 0) {
    throw new Error("sceneExtentM must be finite and positive");
  }
  if (motion.kind !== "finite" || motion.axisPointM === null) return null;
  const growth = 0.55 + 0.35 * Math.tanh(motion.angularRateRadS / 10);
  const halfLength = sceneExtentM * growth;
  const axis = motion.axisDirection;
  const point = motion.axisPointM;
  const [first, second] = orthogonalBasis(axis);
  const handedness = dominantSign(motion.angularVelocityRadS);
  const radius = sceneExtentM * 0.055;
  const helixM = Array.from({ length: GLYPH_POINTS }, (_, index): Vec3 => {
    const fraction = index / (GLYPH_POINTS - 1);
    const phase = -2 * Math.PI + fraction * 4 * Math.PI;
    const axial = (-0.82 + fraction * 1.64) * halfLength;
    return add(add(
      add(point, scale(axis, axial)),
      scale(first, radius * Math.cos(phase)),
    ), scale(second, handedness * radius * Math.sin(phase)));
  });
  const arm = scale(axis, halfLength);
  const axisLineM: [Vec3, Vec3] = [subtract(point, arm), add(point, arm)];
  const radiusLineM: [Vec3, Vec3] = [point, motion.referencePointM];
  for (const line of [axisLineM, helixM, radiusLineM]) {
    if (!line.every(isFiniteVector)) {
      throw new RangeError("screw glyph coordinates must be finite");
    }
  }
  return { axisLineM, helixM, radiusLineM, handedness };
}

function derivativeAt(values: Vec3[], times: number[], index: number): Vec3 {
  const lower = index === 0 ? 0 : index - 1;
  const upper = index === values.length - 1 ? values.length - 1 : index + 1;
  const interval = times[upper] - times[lower];
  if (!(interval > 0)) throw new Error("times must be strictly increasing");
  return scale(subtract(values[upper], values[lower]), 1 / interval);
}

/** Reconstruct revolute-joint screw contributions at one sampled instant. */
export function jointMotionAt(
  times: number[],
  jointPositionsM: Vec3[][],
  jointIds: string[],
  rawIndex: number,
): JointMotionAtTs {
  if (times.length < 3 || jointPositionsM.length !== times.length) {
    throw new Error("joint motion requires at least three aligned samples");
  }
  if (jointPositionsM.some((row) => row.length !== jointIds.length + 1)) {
    throw new Error("each joint row must contain one more point than joint IDs");
  }
  const index = Math.max(0, Math.min(Math.round(rawIndex), times.length - 1));
  // ⚡ Bolt Optimization: Replace chained array maps and reduce with standard single-pass loops to prevent intermediate array allocation and GC pressure in this hot 3D math path
  const absoluteOmega: Vec3[] = [];
  const relativeOmega: Vec3[] = [];

  for (let jointIndex = 0; jointIndex < jointIds.length; jointIndex++) {
    const segments: Vec3[] = [];
    for (let i = 0; i < jointPositionsM.length; i++) {
      const row = jointPositionsM[i];
      segments.push(subtract(row[jointIndex + 1], row[jointIndex]));
    }
    const segment = segments[index];
    const rate = derivativeAt(segments, times, index);
    const lengthSquared = dot(segment, segment);
    if (lengthSquared <= EPSILON) throw new Error("joint segments must be nonzero");
    const omega = scale(cross(segment, rate), 1 / lengthSquared);
    absoluteOmega.push(omega);
    relativeOmega.push(jointIndex === 0 ? omega : subtract(omega, absoluteOmega[jointIndex - 1]));
  }

  const points = jointPositionsM[index];
  const endpoint = points[points.length - 1];

  const contributions: Vec3[] = [];
  const reconstructed: Vec3 = [0, 0, 0];
  for (let i = 0; i < relativeOmega.length; i++) {
    const contribution = cross(relativeOmega[i], subtract(endpoint, points[i]));
    contributions.push(contribution);
    reconstructed[0] += contribution[0];
    reconstructed[1] += contribution[1];
    reconstructed[2] += contribution[2];
  }

  const endpoints: Vec3[] = [];
  for (let i = 0; i < jointPositionsM.length; i++) {
    const row = jointPositionsM[i];
    endpoints.push(row[row.length - 1]);
  }
  const endpointVelocity = derivativeAt(endpoints, times, index);
  return {
    jointIds: [...jointIds],
    axisPointsM: points.slice(0, -1),
    angularVelocityRadS: relativeOmega,
    contributionVelocityMps: contributions,
    endpointVelocityMps: endpointVelocity,
    reconstructionResidualMps: norm(subtract(reconstructed, endpointVelocity)),
  };
}
