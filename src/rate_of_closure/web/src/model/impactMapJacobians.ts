/**
 * Event-section projection and Jacobians for the impact-map port.
 *
 * Mirrors UpstreamDrift `loop_nullspace.event_section` and the Jacobian half of
 * `loop_nullspace.impact_outcome_map` (NSX-83): one FD routine, the analytic
 * rigid kinematic Jacobian, and the closed-form chain rule to the outcomes.
 */

import {
  add,
  clipUnit,
  dot,
  finiteVector,
  identity,
  matMul,
  norm,
  rowTimesMatrix,
  scale,
  skew,
  sub,
  type Matrix,
} from "./impactMapMath";
import {
  STATE_DIM,
  TargetFrame,
  type RigidClubState,
} from "./impactMapGeometry";

const EPSILON = 1e-12;
const MIN_NORMAL = 2 ** -1022; // Smallest normal IEEE 754 binary64 magnitude.
const RATE_DIVISOR = 2 ** 512; // Half the binary64 exponent range.
const DEG = 180 / Math.PI;

function vectorPair(
  gradG: readonly number[], flow: readonly number[],
): [number[], number[]] {
  const gradient = finiteVector(gradG, "gradG");
  const direction = finiteVector(flow, "flow");
  if (!gradient.length || gradient.length !== direction.length) {
    throw new RangeError("gradG and flow must have the same nonzero length");
  }
  return [gradient, direction];
}

function maxMagnitude(vector: readonly number[]): number {
  return vector.reduce((largest, entry) => Math.max(largest, Math.abs(entry)), 0);
}

/** Carry the flow scale separately so projection never needs a physical time shift. */
function sectionFactors(gradG: readonly number[], flow: readonly number[], gT: number) {
  if (!Number.isFinite(gT)) throw new RangeError("event rate must be finite");
  const [gradient, direction] = vectorPair(gradG, flow);
  // Divide every term, including the absolute rejection floor, by the same
  // scale product. Keeping the factors separate avoids forming that product.
  // Scale the larger vector first. The second divisor also bounds the
  // explicit rate and floor, even when one vector is zero or subnormal.
  const gradientMax = maxMagnitude(gradient);
  const flowMax = maxMagnitude(direction);
  const larger = Math.max(1, gradientMax, flowMax);
  const other = Math.max(Math.min(gradientMax, flowMax), Math.max(1, Math.abs(gT)) / larger);
  const [gradientScale, flowScale] = gradientMax >= flowMax ? [larger, other] : [other, larger];
  const normal = gradient.map((entry) => entry / gradientScale);
  const velocity = direction.map((entry) => entry / flowScale);
  const rate = gT / larger / other;
  const floor = 1 / larger / other;
  const denominator = dot(normal, velocity) + rate;
  const magnitude = norm(normal) * norm(velocity) + Math.abs(rate);
  if (Math.abs(denominator) <= EPSILON * Math.max(magnitude, floor)) {
    throw new RangeError(
      "event is not transversal to the flow (g_x f + g_t = 0); " +
        "the event time is undefined",
    );
  }
  const shift = normal.map((entry) => -entry / denominator);
  return { gradient, normal, velocity, shift, gradientScale, flowScale, denominator };
}

/** `|g_x f| / (|g_x||f|)` in [0, 1]; 1 is a head-on crossing. */
export function transversality(gradG: readonly number[], flow: readonly number[]): number {
  const [gradient, direction] = vectorPair(gradG, flow);
  const gradientScale = maxMagnitude(gradient);
  const flowScale = maxMagnitude(direction);
  if (!gradientScale || !flowScale) throw new RangeError("gradG and flow must be nonzero");
  const normal = gradient.map((entry) => entry / gradientScale);
  const velocity = direction.map((entry) => entry / flowScale);
  return Math.min(1, Math.abs(dot(normal, velocity)) / (norm(normal) * norm(velocity)));
}

/** Row `r` with `dt* = r @ dx` (the event-time shift per unit dx). */
export function eventTimeShiftRow(
  gradG: readonly number[], flow: readonly number[], gT = 0,
): number[] {
  const { gradient, normal, shift, gradientScale, flowScale, denominator } =
    sectionFactors(gradG, flow, gT);
  // A subnormal intermediate can lose significant bits before the final
  // division by a small flow scale restores a representable time shift.
  if (gradient.some((entry, i) => entry !== 0 &&
    (Math.abs(normal[i]) < MIN_NORMAL || Math.abs(shift[i]) < MIN_NORMAL))) {
    let rate = gradientScale * flowScale * denominator;
    let divisor = 1;
    if (!Number.isFinite(rate)) {
      // Reduce both operands by the same power of two before rounding the quotient.
      divisor = RATE_DIVISOR;
      rate = (gradientScale / divisor) * flowScale * denominator;
    }
    if (Number.isFinite(rate)) {
      return finiteVector(gradient.map((entry) => -entry / divisor / rate), "event time shift");
    }
  }
  return finiteVector(shift.map((entry) => entry / flowScale), "event time shift");
}

/** Projection `Pi = I + f r` of a state perturbation onto the event section. */
export function eventProjection(
  gradG: readonly number[], flow: readonly number[], gT = 0,
): Matrix {
  const { velocity, shift } = sectionFactors(gradG, flow, gT);
  return identity(velocity.length).map((row, i) =>
    finiteVector(row.map((entry, j) => entry + velocity[i] * shift[j]), "event projection"),
  );
}

const HALF_TURN_DEG = 180;
const TURN_DEG = 2 * HALF_TURN_DEG;

function principalAngle(degrees: number): number {
  // Adding a half-turn before reduction can erase a small signed difference.
  const angle = degrees % TURN_DEG;
  if (angle >= HALF_TURN_DEG) return angle - TURN_DEG;
  if (angle < -HALF_TURN_DEG) return angle + TURN_DEG;
  return angle === 0 ? 0 : angle;
}

function angularDifference(plus: number, minus: number): number {
  const end = principalAngle(plus);
  const start = principalAngle(minus);
  const delta = end - start;
  // Across the cut, subtract offsets from ±180 instead of rounding to a full turn.
  if (delta >= HALF_TURN_DEG) return (end - HALF_TURN_DEG) - (start + HALF_TURN_DEG);
  if (delta < -HALF_TURN_DEG) return (end + HALF_TURN_DEG) - (start - HALF_TURN_DEG);
  return delta;
}

/** `plus - minus`, wrapping flagged entries to [-180, 180). */
export function wrappedDifference(
  plus: readonly number[], minus: readonly number[], wrap: readonly boolean[],
): number[] {
  if (plus.length !== minus.length || plus.length !== wrap.length) {
    throw new RangeError("plus, minus and wrap must have the same length");
  }
  return plus.map((entry, index) =>
    wrap[index] ? angularDifference(entry, minus[index]) : entry - minus[index],
  );
}

/** Require representable central denominators and the exact 2:1 Richardson step ratio. */
export function requireDifferenceStep(step: number): void {
  if (!(step > 0) || !Number.isFinite(2 * step) || 2 * (step / 2) !== step) {
    throw new RangeError(`step must be positive with a finite double and exact half, got ${step}`);
  }
}

/** Richardson-extrapolated central-difference Jacobian of `fn` at zero. */
export function centralDifferenceJacobian(
  fn: (dx: number[]) => number[],
  dim: number,
  step: number,
  wrap: readonly boolean[],
): Matrix {
  if (!Number.isInteger(dim) || dim <= 0) {
    throw new RangeError("dim must be a positive integer");
  }
  requireDifferenceStep(step);
  const base = fn(new Array(dim).fill(0));
  if (wrap.length !== base.length) throw new RangeError("wrap must match the output length");
  const jacobian: Matrix = base.map(() => new Array(dim).fill(Number.NaN));
  for (let column = 0; column < dim; column += 1) {
    const estimates: number[][] = [];
    for (const h of [step, 0.5 * step]) {
      const delta = new Array(dim).fill(0);
      delta[column] = h;
      const plus = fn(delta);
      const minus = fn(delta.map((entry) => -entry));
      estimates.push(
        wrappedDifference(plus, minus, wrap).map((entry) => entry / (2 * h)),
      );
    }
    const columnValues = estimates[1].map(
      (entry, row) => (4 * entry - estimates[0][row]) / 3,
    );
    const bad = base
      .map((value, row) => Number.isFinite(value) && !Number.isFinite(columnValues[row]))
      .flatMap((isBad, row) => (isBad ? [row] : []));
    if (bad.length > 0) {
      throw new RangeError(`output ${bad} undefined within step ${step}`);
    }
    base.forEach((value, row) => {
      jacobian[row][column] = Number.isFinite(value) ? columnValues[row] : Number.NaN;
    });
  }
  return jacobian;
}

export interface KinematicJacobian {
  dv: Matrix;
  dn: Matrix;
}

/** Closed-form `dv_face/dx` and `dn/dx` (each 3 x 12) at a state. */
export function rigidKinematicJacobian(state: RigidClubState): KinematicJacobian {
  const lever = state.faceOffsetM();
  const normal = state.rotation.map(
    (row) => dot(row, state.faceSpec.axes()[0]),
  );
  const dv: Matrix = Array.from({ length: 3 }, () => new Array(STATE_DIM).fill(0));
  const dn: Matrix = Array.from({ length: 3 }, () => new Array(STATE_DIM).fill(0));
  const rotationTerm = matMul(skew(state.angularVelocityRps), skew(lever))
    .map((row) => row.map((entry) => -entry));
  const normalSkew = skew(normal).map((row) => row.map((entry) => -entry));
  const leverSkew = skew(lever);
  for (let row = 0; row < 3; row += 1) {
    for (let column = 0; column < 3; column += 1) {
      dv[row][3 + column] = rotationTerm[row][column];
      dv[row][6 + column] = row === column ? 1 : 0;
      dv[row][9 + column] = -leverSkew[row][column];
      dn[row][3 + column] = normalSkew[row][column];
    }
  }
  return { dv, dn };
}

function headingGrad(frame: TargetFrame, vector: readonly number[]): number[] {
  const [x, y] = frame.components(vector);
  const sign = frame.lateralSign;
  const numerator = sub(scale(frame.yT, x * -sign), scale(frame.xT, -sign * y));
  return scale(numerator, DEG / (x * x + y * y));
}

function elevationGrad(frame: TargetFrame, vector: readonly number[]): number[] {
  const [x, y, z] = frame.components(vector);
  const horizontal = Math.hypot(x, y);
  const dh = scale(add(scale(frame.xT, x), scale(frame.yT, y)), 1 / horizontal);
  const numerator = sub(scale(frame.zT, horizontal), scale(dh, z));
  return scale(numerator, DEG / (horizontal * horizontal + z * z));
}

function spinLoftGrads(
  v: readonly number[], n: readonly number[],
): [number[], number[]] {
  const nv = norm(v);
  const nn = norm(n);
  const cosine = clipUnit(dot(v, n) / (nv * nn));
  const factor = -DEG / Math.sqrt(Math.max(1 - cosine * cosine, 1e-300));
  return [
    scale(sub(scale(n, 1 / nn), scale(v, cosine / nv)), factor / nv),
    scale(sub(scale(v, 1 / nv), scale(n, cosine / nn)), factor / nn),
  ];
}

function requireKinematics(kin: KinematicJacobian): void {
  for (const key of ["dv", "dn"] as const) {
    const matrix = kin[key];
    if (!Array.isArray(matrix) || matrix.length !== 3) {
      throw new RangeError(`${key} must contain three rows`);
    }
    for (const row of matrix) {
      if (!Array.isArray(row)) throw new RangeError(`${key} must contain numeric rows`);
      finiteVector(row, key, STATE_DIM);
    }
  }
}

/** Chain rule from `(dv_face, dn)` to the six outcomes (6 x 12, closed form). */
export function analyticOutcomeJacobian(
  kin: KinematicJacobian, v: readonly number[], n: readonly number[], frame: TargetFrame,
): Matrix {
  requireKinematics(kin);
  const [dvSpin, dnSpin] = spinLoftGrads(v, n);
  return [
    rowTimesMatrix(headingGrad(frame, n), kin.dn),
    rowTimesMatrix(headingGrad(frame, v), kin.dv),
    rowTimesMatrix(elevationGrad(frame, v), kin.dv),
    rowTimesMatrix(elevationGrad(frame, n), kin.dn),
    add(rowTimesMatrix(dvSpin, kin.dv), rowTimesMatrix(dnSpin, kin.dn)),
    rowTimesMatrix(scale(v, 1 / norm(v)), kin.dv),
  ];
}
