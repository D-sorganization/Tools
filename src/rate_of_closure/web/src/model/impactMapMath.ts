/**
 * Vector/matrix algebra and DbC validators shared by the impact-map port.
 *
 * Pure functions only: no state, no event or outcome knowledge. Every public
 * helper validates its inputs and throws `RangeError` with a named message.
 */

export type Vec3 = [number, number, number];
export type Matrix = number[][];

export const EPSILON = 1e-12;

export function finiteVector(
  value: readonly number[], name: string, length?: number,
): number[] {
  const expected = length ?? value.length;
  const components = [...value];
  if (components.length !== expected || !components.every(Number.isFinite)) {
    throw new RangeError(`${name} must contain ${expected} finite components`);
  }
  return components;
}

export function finiteVec3(value: readonly number[], name: string): Vec3 {
  return finiteVector(value, name, 3) as Vec3;
}

export function unitVec3(value: readonly number[], name: string): Vec3 {
  const vector = finiteVec3(value, name);
  // A finite plane normal may have an unrepresentable length. Scale down
  // before measuring it, without enlarging vectors below the absolute cutoff.
  const divisor = Math.max(1, ...vector.map(Math.abs));
  const scaled = vector.map((component) => component / divisor);
  const magnitude = norm(scaled);
  if (magnitude < 1e-9) throw new RangeError(`${name} must be nonzero`);
  return scaled.map((component) => component / magnitude) as Vec3;
}

export function requireRotation(
  rotation: readonly (readonly number[])[], name: string,
): Matrix {
  if (rotation.length !== 3 || rotation.some((row) => row.length !== 3)) {
    throw new RangeError(`${name} must be a 3x3 matrix`);
  }
  const matrix = rotation.map((row) => finiteVector(row, name, 3));
  const product = matMul(transpose(matrix), matrix);
  const orthoError = Math.max(
    ...product.flatMap((row, i) => row.map((entry, j) => Math.abs(entry - (i === j ? 1 : 0)))),
  );
  // Overflow can yield NaN for both errors. Require proof of both bounds.
  if (!(orthoError <= 1e-9 && Math.abs(determinant(matrix) - 1) <= 1e-9)) {
    throw new RangeError(`${name} must be a proper rotation matrix`);
  }
  return matrix;
}

export const dot = (a: readonly number[], b: readonly number[]): number =>
  a.reduce((sum, entry, index) => sum + entry * b[index], 0);

export const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];

export const norm = (a: readonly number[]): number => Math.hypot(...a);

export const scale = (a: readonly number[], factor: number): number[] =>
  a.map((entry) => entry * factor);

export const add = (a: readonly number[], b: readonly number[]): number[] =>
  a.map((entry, index) => entry + b[index]);

export const sub = (a: readonly number[], b: readonly number[]): number[] =>
  a.map((entry, index) => entry - b[index]);

export function matVec(
  matrix: readonly (readonly number[])[], vector: readonly number[],
): number[] {
  return matrix.map((row) => dot(row, vector));
}

export function matMul(
  a: readonly (readonly number[])[], b: readonly (readonly number[])[],
): Matrix {
  if (a.some((row) => row.length !== b.length)) {
    throw new RangeError("matrix shapes do not conform");
  }
  return a.map((row) =>
    b[0].map((_, column) =>
      row.reduce((sum, entry, index) => sum + entry * b[index][column], 0),
    ),
  );
}

export const transpose = (matrix: readonly (readonly number[])[]): Matrix =>
  matrix[0].map((_, column) => matrix.map((row) => row[column]));

export const determinant = (m: Matrix): number =>
  m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) -
  m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) +
  m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);

export const skew = (v: readonly number[]): Matrix => [
  [0, -v[2], v[1]],
  [v[2], 0, -v[0]],
  [-v[1], v[0], 0],
];

export const identity = (size: number): Matrix =>
  Array.from({ length: size }, (_, row) =>
    Array.from({ length: size }, (_, column) => (row === column ? 1 : 0)),
  );

export const rowTimesMatrix = (
  row: readonly number[], matrix: readonly (readonly number[])[],
): number[] =>
  matrix[0].map((_, column) =>
    row.reduce((sum, entry, index) => sum + entry * matrix[index][column], 0),
  );

// Dekker split for the 53-bit binary64 significand (27 high/low shift).
const SPLITTER = 2 ** 27 + 1;
const MAX_BINARY_EXPONENT = 1023;

function splitHigh(value: number): number {
  const shifted = SPLITTER * value;
  return shifted - (shifted - value);
}

function productError(left: number, right: number, product: number): number {
  const highLeft = splitHigh(left);
  const highRight = splitHigh(right);
  const lowLeft = left - highLeft;
  const lowRight = right - highRight;
  return ((highLeft * highRight - product + lowLeft * highRight)
    + highLeft * lowRight) + lowLeft * lowRight;
}

/** Recover the trailing product bits that determine nearly parallel cross products. */
function minor(left: number, right: number, otherLeft: number, otherRight: number): number {
  const first = left * right;
  const second = otherLeft * otherRight;
  return (first - second)
    + (productError(left, right, first) - productError(otherLeft, otherRight, second));
}

function binaryScaled(vector: readonly number[]): Vec3 {
  // A power of two keeps the original significands and bounds the splitter.
  const exponent = Math.floor(Math.log2(Math.max(...vector.map(Math.abs))));
  const divisor = 2 ** Math.min(MAX_BINARY_EXPONENT, exponent);
  return vector.map((entry) => entry / divisor) as Vec3;
}

/** Spin-loft angle and oriented plane for a differentiable impact map. */
export function spinLoftGeometry(velocity: readonly number[], normal: readonly number[]) {
  const travel = unitVec3(velocity, "face velocity");
  const face = unitVec3(normal, "face normal");
  // The sine remains resolved even when the cosine rounds to ±1.
  // Form both arguments before rounding either vector to unit length.
  const scaledVelocity = binaryScaled(velocity);
  const scaledNormal = binaryScaled(normal);
  const [vx, vy, vz] = scaledVelocity;
  const [nx, ny, nz] = scaledNormal;
  const plane = [minor(vy, nz, vz, ny), minor(vz, nx, vx, nz), minor(vx, ny, vy, nx)];
  const peak = Math.max(...plane.map(Math.abs));
  if (peak === 0) {
    throw new RangeError("spin loft has no unique derivative for collinear velocity and normal");
  }
  // Scale first so a subnormal sine never needs a representable reciprocal.
  const axis = unitVec3(plane.map((entry) => entry / peak), "spin loft axis");
  const angleRad = Math.atan2(norm(plane), dot(scaledVelocity, scaledNormal));
  return { travel, face, axis, angleRad };
}

/** Rodrigues rotation matrix for a rotation vector. */
export function expSo3(rotvec: readonly number[]): Matrix {
  const w = finiteVec3(rotvec, "rotvec");
  const angle = norm(w);
  const k = skew(w);
  const kSquared = matMul(k, k);
  if (angle < 1e-8) {
    return identity(3).map((row, i) =>
      row.map((entry, j) => entry + k[i][j] + 0.5 * kSquared[i][j]),
    );
  }
  const sine = Math.sin(angle) / angle;
  const cosine = (1 - Math.cos(angle)) / (angle * angle);
  return identity(3).map((row, i) =>
    row.map((entry, j) => entry + sine * k[i][j] + cosine * kSquared[i][j]),
  );
}
