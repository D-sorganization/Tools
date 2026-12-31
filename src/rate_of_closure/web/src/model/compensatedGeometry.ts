/**
 * Compensated products for finite three-vectors. Callers scale the inputs
 * before splitting so the 27-bit shift and the leading products stay finite.
 */

// Dekker's split for the 53-bit binary64 significand.
const SPLITTER = 2 ** 27 + 1;
const MAX_BINARY_EXPONENT = 1023;

/** Return the common power-of-two scale of a finite vector, or zero at rest. */
export function binaryScale(vector: readonly number[]): number {
  const exponent = Math.floor(Math.log2(Math.max(...vector.map(Math.abs))));
  return 2 ** Math.min(MAX_BINARY_EXPONENT, exponent);
}

function highPart(value: number): number {
  const shifted = value * SPLITTER;
  return shifted - (shifted - value);
}

function productTail(left: number, right: number, product: number): number {
  const highLeft = highPart(left);
  const highRight = highPart(right);
  const lowLeft = left - highLeft;
  const lowRight = right - highRight;
  return ((highLeft * highRight - product + lowLeft * highRight)
    + highLeft * lowRight) + lowLeft * lowRight;
}

function determinant(topLeft: number, topRight: number, bottomLeft: number, bottomRight: number): number {
  const positive = topLeft * bottomRight;
  const negative = topRight * bottomLeft;
  return (positive - negative)
    + (productTail(topLeft, bottomRight, positive) - productTail(topRight, bottomLeft, negative));
}

/** Recover low bits lost to cancellation in a scaled three-term projection. */
export function compensatedDot(spin: readonly number[], travel: readonly number[]): number {
  let sum = 0;
  let tail = 0;
  for (const [index, component] of spin.entries()) {
    const product = component * travel[index];
    const next = sum + product;
    const roundedProduct = next - sum;
    tail += (sum - (next - roundedProduct)) + (product - roundedProduct);
    tail += productTail(component, travel[index], product);
    sum = next;
  }
  return sum + tail;
}

/** Preserve nearly cancelling products in the cross of two scaled three-vectors. */
export function compensatedCross(
  [ax, ay, az]: readonly number[], [bx, by, bz]: readonly number[],
): [number, number, number] {
  return [
    determinant(ay, az, by, bz),
    determinant(az, ax, bz, bx),
    determinant(ax, ay, bx, by),
  ];
}

const FRACTION_BITS = 52;
const IMPLICIT_BIT = 1n << BigInt(FRACTION_BITS);
const UNIT_EXPONENT = -1074; // Number.MIN_VALUE = 2^-1074.

/** Exact signed count of the smallest binary64 unit, including subnormals. */
export function binaryUnits(value: number): bigint {
  if (!Number.isFinite(value)) throw new RangeError("binary units require a finite value");
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, Math.abs(value));
  const bits = view.getBigUint64(0);
  const exponent = bits >> BigInt(FRACTION_BITS);
  const fraction = bits & (IMPLICIT_BIT - 1n);
  const units = exponent === 0n ? fraction : (IMPLICIT_BIT + fraction) << (exponent - 1n);
  return value < 0 ? -units : units;
}

/** Round a sum of products of two or three binaryUnits factors, ties to even. */
export function roundedProduct(product: bigint, factors: 2 | 3, quantity: string): number {
  if (product === 0n) return 0;
  const magnitude = product < 0n ? -product : product;
  const exponent = factors * UNIT_EXPONENT;
  // Retain at most 53 bits and never place the last bit below Number.MIN_VALUE.
  const shift = Math.max(UNIT_EXPONENT - exponent, magnitude.toString(2).length - (FRACTION_BITS + 1));
  const discarded = BigInt(shift);
  let significand = magnitude >> discarded;
  const remainder = magnitude - (significand << discarded);
  const halfway = 1n << (discarded - 1n);
  if (remainder > halfway || (remainder === halfway && significand % 2n !== 0n)) {
    significand += 1n;
  }
  const value = Number(significand) * 2 ** (shift + exponent);
  if (!Number.isFinite(value)) throw new RangeError(`${quantity} must be finite`);
  return product < 0n ? -value : value;
}

/** Round a rational count of Number.MIN_VALUE units once, ties to even. */
export function roundedUnitRatio(numerator: bigint, denominator: bigint): number {
  if (denominator === 0n) throw new RangeError("zero denominator in binary unit ratio");
  const magnitude = numerator < 0n ? -numerator : numerator;
  const divisor = denominator < 0n ? -denominator : denominator;
  // The whole part determines the spacing, including the subnormal plateau.
  // Keep the fractional remainder until the final rounding decision.
  const bits = (magnitude / divisor).toString(2).length;
  const shift = Math.max(0, bits - (FRACTION_BITS + 1));
  const quantum = divisor << BigInt(shift);
  let significand = magnitude / quantum;
  const twiceRemainder = 2n * (magnitude % quantum);
  if (twiceRemainder > quantum || (twiceRemainder === quantum && significand % 2n !== 0n)) {
    significand += 1n;
  }
  if (significand === 0n) return 0;
  const value = Number(significand) * 2 ** (UNIT_EXPONENT + shift);
  if (!Number.isFinite(value)) throw new RangeError("binary unit ratio must be finite");
  return (numerator < 0n) !== (denominator < 0n) ? -value : value;
}
