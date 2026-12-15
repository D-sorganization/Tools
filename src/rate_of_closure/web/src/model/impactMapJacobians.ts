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
const DEG = 180 / Math.PI;

function vectorPair(
  gradG: readonly number[], flow: readonly number[],
): [number[], number[]] {
  const gradient = finiteVector(gradG, "gradG");
  const direction = finiteVector(flow, "flow");
  if (gradient.length !== direction.length) {
    throw new RangeError("gradG and flow must have the same length");
  }
  return [gradient, direction];
}

function denominator(gradG: readonly number[], flow: readonly number[], gT: number): number {
  const value = dot(gradG, flow) + gT;
  const magnitude = norm(gradG) * norm(flow) + Math.abs(gT);
  if (Math.abs(value) <= EPSILON * Math.max(magnitude, 1)) {
    throw new RangeError(
      "event is not transversal to the flow (g_x f + g_t = 0); " +
        "the event time is undefined",
    );
  }
  return value;
}

/** `|g_x f| / (|g_x||f|)` in [0, 1]; 1 is a head-on crossing. */
export function transversality(gradG: readonly number[], flow: readonly number[]): number {
  const [gradient, direction] = vectorPair(gradG, flow);
  const magnitude = norm(gradient) * norm(direction);
  if (magnitude <= 0) throw new RangeError("gradG and flow must be nonzero");
  return Math.abs(dot(gradient, direction)) / magnitude;
}

/** Row `r` with `dt* = r @ dx` (the event-time shift per unit dx). */
export function eventTimeShiftRow(
  gradG: readonly number[], flow: readonly number[], gT = 0,
): number[] {
  const [gradient, direction] = vectorPair(gradG, flow);
  const denom = denominator(gradient, direction, gT);
  return gradient.map((entry) => -entry / denom);
}

/** Projection `Pi = I + f r` of a state perturbation onto the event section. */
export function eventProjection(
  gradG: readonly number[], flow: readonly number[], gT = 0,
): Matrix {
  const [gradient, direction] = vectorPair(gradG, flow);
  const shift = eventTimeShiftRow(gradient, direction, gT);
  return identity(direction.length).map((row, i) =>
    row.map((entry, j) => entry + direction[i] * shift[j]),
  );
}

/** `plus - minus`, wrapping flagged entries to [-180, 180). */
export function wrappedDifference(
  plus: readonly number[], minus: readonly number[], wrap: readonly boolean[],
): number[] {
  if (plus.length !== minus.length || plus.length !== wrap.length) {
    throw new RangeError("plus, minus and wrap must have the same length");
  }
  return plus.map((entry, index) => {
    const difference = entry - minus[index];
    return wrap[index] ? (((difference + 180) % 360) + 360) % 360 - 180 : difference;
  });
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
  if (!(step > 0)) throw new RangeError(`step must be positive, got ${step}`);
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

/** Chain rule from `(dv_face, dn)` to the six outcomes (6 x 12, closed form). */
export function analyticOutcomeJacobian(
  kin: KinematicJacobian, v: readonly number[], n: readonly number[], frame: TargetFrame,
): Matrix {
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
