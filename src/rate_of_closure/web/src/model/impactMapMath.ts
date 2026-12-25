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

export const clipUnit = (value: number): number => Math.max(-1, Math.min(1, value));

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
