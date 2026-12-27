/** Renderer-free vector algebra shared by joint motion and COM geometry. */
import type { Vec3 } from "./screwAnalysis";

export const MIN_NORMAL = 2 ** -1022; // Smallest normal IEEE 754 binary64 value.

export const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
export const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1],
  a[2] * b[0] - a[0] * b[2],
  a[0] * b[1] - a[1] * b[0],
];
export const norm = (a: Vec3): number => Math.hypot(a[0], a[1], a[2]);

export const canon = (x: number): number => (x === 0 ? 0 : x);
export const canonVec = (v: readonly number[]): Vec3 => [canon(v[0]), canon(v[1]), canon(v[2])];

// All nonzero subnormals land in [2^-306, 2^-254), so their squares are normal.
const SUBNORMAL_LIFT = 2 ** 768;
const lift = (v: Vec3): Vec3 => canonVec(v.map((value) => value * SUBNORMAL_LIFT));

/** Normalize a nonzero direction before its norm loses significant bits. */
export function unitAxis(vector: Vec3, magnitude: number): Vec3 {
  if (magnitude < MIN_NORMAL) {
    vector = lift(vector);
    magnitude = norm(vector);
  }
  return canonVec(vector.map((value) => value / magnitude));
}

/** A common binary scale on omega and velocity cancels from pitch and offset. */
export function comGeometry(omega: Vec3, velocity: Vec3, spin: number) {
  let axisHat: Vec3;
  let basis: Vec3;
  let divisor: number;
  if (spin < MIN_NORMAL) {
    basis = lift(omega);
    velocity = lift(velocity);
    if (!velocity.every(Number.isFinite)) throw new RangeError("screw output overflows float64");
    divisor = dot(basis, basis);
    axisHat = unitAxis(basis, norm(basis));
  } else {
    axisHat = basis = unitAxis(omega, spin);
    divisor = spin;
  }
  const pitch = dot(basis, velocity) / divisor;
  const offset = canonVec(cross(basis, velocity).map((value) => value / divisor));
  return { axisHat, pitch, offset };
}
