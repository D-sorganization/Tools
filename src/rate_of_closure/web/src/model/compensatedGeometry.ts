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
