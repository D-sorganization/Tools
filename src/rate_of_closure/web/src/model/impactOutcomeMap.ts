/**
 * Event-triggered impact outcome map — deterministic TypeScript port.
 *
 * Mirrors UpstreamDrift `loop_nullspace.impact_outcome_map` (NSX-83): the one
 * place that turns a club state at the physical impact event (face centre
 * reaching the ball plane) into launch-monitor outcomes and their Jacobians.
 * `jacobian` is the event-section one (`J_y Pi`, the timing/saltation
 * correction); `jacobianFixedTime` is a labelled diagnostic only.
 *
 * The port is pinned by `impactOutcomeMap.test.ts` against a golden fixture
 * generated from the Python implementation, with the fixture bytes hash-pinned.
 */

import {
  add,
  cross,
  dot,
  finiteVector,
  matMul,
  matVec,
  norm,
  spinLoftGeometry,
  type Vec3,
} from "./impactMapMath";
import {
  BallPlaneEvent,
  RigidClubState,
  STATE_DIM,
  TargetFrame,
} from "./impactMapGeometry";
import {
  analyticOutcomeJacobian,
  centralDifferenceJacobian,
  eventProjection,
  eventTimeShiftRow,
  requireDifferenceStep,
  transversality,
  type KinematicJacobian,
} from "./impactMapJacobians";

export const OUTCOME_NAMES = [
  "face_angle_deg",
  "club_path_deg",
  "attack_angle_deg",
  "dynamic_loft_deg",
  "spin_loft_deg",
  "clubhead_speed_mps",
] as const;

export type OutcomeName = (typeof OUTCOME_NAMES)[number];

export const DEFAULT_STEP = 1e-4;
export const EVENT_TOLERANCE_M = 1e-6;
export const GRAZING_TRANSVERSALITY = 0.1;
export const MIN_IMPACT_SPEED_MPS = 1.0;
export const FIXED_TIME_LABEL =
  "DIAGNOSTIC ONLY: fixed-time sensitivity omits the event-time shift; " +
  "use the event-section Jacobian";

const DEG = 180 / Math.PI;
const EPSILON = 1e-12;
const WRAPPED: readonly boolean[] = OUTCOME_NAMES.map(
  (name) => name === "face_angle_deg" || name === "club_path_deg",
);

function elevation(frame: TargetFrame, vector: readonly number[]): number {
  const [x, y, z] = frame.components(vector);
  return Math.atan2(z, Math.hypot(x, y)) * DEG;
}

function heading(frame: TargetFrame, vector: readonly number[]): number | null {
  const [x, y] = frame.components(vector);
  if (Math.hypot(x, y) <= EPSILON) return null;
  return Math.atan2(-frame.lateralSign * y, x) * DEG;
}

function faceVelocity(state: RigidClubState): Vec3 {
  return add(
    state.velocityMps,
    cross(state.angularVelocityRps, state.faceOffsetM()),
  ) as Vec3;
}

interface OutcomeVector {
  loftAxis?: Vec3;
  values: number[];
  unavailable: Record<string, string>;
}

function outcomeVector(state: RigidClubState, frame: TargetFrame): OutcomeVector {
  const velocity = faceVelocity(state);
  const speed = norm(velocity);
  if (!Number.isFinite(speed)) throw new RangeError("clubhead speed must be finite");
  if (speed < MIN_IMPACT_SPEED_MPS) {
    throw new RangeError(
      `clubhead speed ${speed} m/s at impact is below the ` +
        `${MIN_IMPACT_SPEED_MPS} m/s minimum`,
    );
  }
  const unavailable: Record<string, string> = {};
  const path = heading(frame, velocity);
  if (path === null) unavailable.club_path_deg = "velocity has no horizontal component";
  const values = [
    Number.NaN,
    path ?? Number.NaN,
    elevation(frame, velocity),
    Number.NaN,
    Number.NaN,
    speed,
  ];
  if (state.faceUnobservableReason !== null) {
    const reason = `face unobservable: ${state.faceUnobservableReason}`;
    for (const name of ["face_angle_deg", "dynamic_loft_deg", "spin_loft_deg"]) {
      unavailable[name] = reason;
    }
    return { values, unavailable };
  }
  const normal = matVec(state.rotation, state.faceSpec.axes()[0]);
  const faceAngle = heading(frame, normal);
  if (faceAngle === null) unavailable.face_angle_deg = "face normal has no horizontal part";
  values[0] = faceAngle ?? Number.NaN;
  values[3] = elevation(frame, normal);
  const { axis, angleRad } = spinLoftGeometry(velocity, normal);
  values[4] = angleRad * DEG;
  return { values, unavailable, loftAxis: axis };
}

export interface OutcomeRecord {
  value: number;
  units: "deg" | "m/s";
  allocationDependence: "INVARIANT" | "UNAVAILABLE";
  reason: string | null;
}

export interface ImpactOutcomeMapTs {
  names: readonly OutcomeName[];
  values: number[];
  jacobian: number[][];
  jacobianFixedTime: number[][];
  projection: number[][];
  eventTimeShiftRow: number[];
  outcomeRates: number[];
  records: Record<OutcomeName, OutcomeRecord>;
  unavailable: Record<string, string>;
  jacobianMethod: "central_fd" | "analytic";
  transversality: number;
  reliability: "LINEAR_OK" | "UNRELIABLE_LINEAR_ESTIMATE";
  reliabilityNote: string;
  section: "event";
  fixedTimeLabel: string;
}

export interface ImpactOutcomeMapOptions {
  flow: (state: RigidClubState) => readonly number[];
  kinematicJacobian?: (state: RigidClubState) => KinematicJacobian;
  step?: number;
  checkOnEvent?: boolean;
}

function reliabilityFor(value: number): [ImpactOutcomeMapTs["reliability"], string] {
  if (value < GRAZING_TRANSVERSALITY) {
    return [
      "UNRELIABLE_LINEAR_ESTIMATE",
      `near-grazing contact (transversality ${value.toPrecision(3)} < ` +
        `${GRAZING_TRANSVERSALITY}); the event-time shift is not linear, ` +
        "Monte Carlo is required",
    ];
  }
  return ["LINEAR_OK", ""];
}

function outcomeRecords(
  values: readonly number[], unavailable: Record<string, string>,
): Record<OutcomeName, OutcomeRecord> {
  return Object.fromEntries(
    OUTCOME_NAMES.map((name, index) => {
      const reason = unavailable[name] ?? null;
      return [name, {
        value: reason === null ? values[index] : Number.NaN,
        units: name.endsWith("_mps") ? "m/s" : "deg",
        allocationDependence: reason === null ? "INVARIANT" : "UNAVAILABLE",
        reason,
      }];
    }),
  ) as Record<OutcomeName, OutcomeRecord>;
}

function jacobianAt(
  state: RigidClubState,
  frame: TargetFrame,
  { values, loftAxis }: OutcomeVector,
  options: ImpactOutcomeMapOptions,
  step: number,
): [number[][], ImpactOutcomeMapTs["jacobianMethod"]] {
  if (options.kinematicJacobian === undefined) {
    return [
      centralDifferenceJacobian(
        (dx) => {
          const probe = outcomeVector(state.retract(dx), frame);
          // Keep probes in the base plane normal's open hemisphere.
          // A secant across alignment hides a nonzero one-sided slope.
          if (loftAxis && probe.loftAxis && dot(loftAxis, probe.loftAxis) <= 0) {
            throw new RangeError("spin loft is unresolved within step. Reduce step or use analytic derivatives.");
          }
          return probe.values;
        },
        STATE_DIM,
        step,
        WRAPPED,
      ),
      "central_fd",
    ];
  }
  const normal = state.faceUnobservableReason === null
    ? matVec(state.rotation, state.faceSpec.axes()[0])
    : [0, 0, 0];
  const fixed = analyticOutcomeJacobian(
    options.kinematicJacobian(state), faceVelocity(state), normal, frame,
  );
  values.forEach((value, row) => {
    if (!Number.isFinite(value)) fixed[row] = fixed[row].map(() => Number.NaN);
  });
  return [fixed, "analytic"];
}

/** Only a declared observation gap may produce a NaN row in the section map. */
function sectionOutputs(
  fixed: number[][],
  projection: number[][],
  flow: readonly number[],
  { values, unavailable }: OutcomeVector,
) {
  const jacobian = matMul(fixed, projection);
  const outcomeRates = matVec(fixed, flow);
  OUTCOME_NAMES.forEach((name, row) => {
    if (unavailable[name] !== undefined) return;
    if (!Number.isFinite(values[row])) throw new RangeError(`${name} must be finite`);
    finiteVector(fixed[row], `${name} fixed-time Jacobian`, STATE_DIM);
    finiteVector(jacobian[row], `${name} section Jacobian`, STATE_DIM);
    if (!Number.isFinite(outcomeRates[row])) throw new RangeError(`${name} rate must be finite`);
  });
  return { jacobian, outcomeRates };
}

/**
 * Outcome map at the impact event with event-section Jacobians.
 *
 * Postconditions: `jacobian @ flow == 0` on available rows (a pure time shift
 * along the flow changes no event outcome); unavailable outcome rows are NaN.
 *
 * @throws RangeError if the state is off the event, the step is unusable,
 *   the event is not transversal, observed spin loft is nondifferentiable
 *   or unresolved by the stencil, or an available result is nonfinite.
 */
export function impactOutcomeMap(
  state: RigidClubState,
  event: BallPlaneEvent,
  frame: TargetFrame,
  options: ImpactOutcomeMapOptions,
): ImpactOutcomeMapTs {
  if (!(state instanceof RigidClubState)) throw new TypeError("state must be a RigidClubState");
  if (!(event instanceof BallPlaneEvent)) throw new TypeError("event must be a BallPlaneEvent");
  if (!(frame instanceof TargetFrame)) throw new TypeError("frame must be a TargetFrame");
  if (typeof options?.flow !== "function") throw new TypeError("flow must be a function");
  const step = options.step ?? DEFAULT_STEP;
  requireDifferenceStep(step);
  const eventValue = event.value(state);
  if ((options.checkOnEvent ?? true) && Math.abs(eventValue) > EVENT_TOLERANCE_M) {
    throw new RangeError(
      `state is not on the event (|g| = ${Math.abs(eventValue).toPrecision(3)} m); ` +
        "advance it to the event first",
    );
  }
  const outcomes = outcomeVector(state, frame);
  const { values, unavailable } = outcomes;
  const [fixed, jacobianMethod] = jacobianAt(state, frame, outcomes, options, step);
  const flow = options.flow(state);
  const gradient = event.gradient(state);
  const projection = eventProjection(gradient, flow);
  const trans = transversality(gradient, flow);
  const [reliability, reliabilityNote] = reliabilityFor(trans);
  const { jacobian, outcomeRates } = sectionOutputs(fixed, projection, flow, outcomes);
  return {
    names: OUTCOME_NAMES,
    values,
    jacobian,
    jacobianFixedTime: fixed,
    projection,
    eventTimeShiftRow: eventTimeShiftRow(gradient, flow),
    outcomeRates,
    records: outcomeRecords(values, unavailable),
    unavailable,
    jacobianMethod,
    transversality: trans,
    reliability,
    reliabilityNote,
    section: "event",
    fixedTimeLabel: FIXED_TIME_LABEL,
  };
}

export {
  advanceConstantTwist,
  BallPlaneEvent,
  ClubFaceSpec,
  constantTwistFlow,
  DEFAULT_TARGET_FRAME,
  NATIVE_CLUB_FACE,
  RigidClubState,
  STATE_DIM,
  TargetFrame,
} from "./impactMapGeometry";
export { expSo3 } from "./impactMapMath";
export {
  analyticOutcomeJacobian,
  centralDifferenceJacobian,
  eventProjection,
  eventTimeShiftRow,
  rigidKinematicJacobian,
  transversality,
  wrappedDifference,
  type KinematicJacobian,
} from "./impactMapJacobians";
export {
  add,
  cross,
  dot,
  matMul,
  matVec,
  norm,
  type Matrix,
  type Vec3,
} from "./impactMapMath";
