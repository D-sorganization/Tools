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
const LIFT_EXPONENT = 768;
// Leave room for dot and cross products when the velocity alone is subnormal.
const TARGET_SPIN_EXPONENT = 256;
const lift = (v: Vec3, scale: number): Vec3 => canonVec(v.map((value) => value * scale));

/** Normalize a nonzero direction before its norm loses significant bits. */
export function unitAxis(vector: Vec3, magnitude: number): Vec3 {
  if (magnitude < MIN_NORMAL) {
    vector = lift(vector, 2 ** LIFT_EXPONENT);
    magnitude = norm(vector);
  }
  return canonVec(vector.map((value) => value / magnitude));
}

/** A common binary scale on omega and velocity cancels from pitch and offset. */
export function comGeometry(omega: Vec3, velocity: Vec3, spin: number, speed: number) {
  let axisHat: Vec3;
  let basis: Vec3;
  let divisor: number;
  if (spin < MIN_NORMAL || (speed > 0 && speed < MIN_NORMAL)) {
    const exponent = TARGET_SPIN_EXPONENT - Math.floor(Math.log2(spin));
    const scale = 2 ** Math.min(LIFT_EXPONENT, exponent);
    basis = lift(omega, scale);
    velocity = lift(velocity, scale);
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
