import { describe, expect, it } from "vitest";

import {
  BallPlaneEvent,
  DEFAULT_TARGET_FRAME,
  RigidClubState,
  STATE_DIM,
  constantTwistFlow,
  impactOutcomeMap,
  rigidKinematicJacobian,
  type KinematicJacobian,
  type Vec3,
} from "./impactOutcomeMap";

const plane = new BallPlaneEvent([0, 0, 0], [0, -1, 0]);

function club(velocityMps: Vec3 = [0, -64, 0], faceUnobservableReason: string | null = null) {
  return new RigidClubState({
    originM: [0, 0, 0],
    rotation: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    velocityMps,
    angularVelocityRps: [0, 0, 0],
    faceUnobservableReason,
  });
}

function evaluate(state: RigidClubState, kin: KinematicJacobian, flow = constantTwistFlow(state)) {
  return impactOutcomeMap(state, plane, DEFAULT_TARGET_FRAME, {
    flow: () => flow,
    kinematicJacobian: () => kin,
  });
}

describe("impact outcome row integrity (#6383)", () => {
  it("keeps finite speed sensitivities alongside intentionally unavailable face rows", () => {
    const state = club(undefined, "unobserved");
    const map = evaluate(state, rigidKinematicJacobian(state));
    expect(map.records.clubhead_speed_mps.value).toBe(64);
    expect(map.jacobian[5][7]).toBe(-1);
    expect(map.outcomeRates[5]).toBe(0);
    for (const row of [0, 3, 4]) {
      expect(map.jacobianFixedTime[row].every(Number.isNaN)).toBe(true);
      expect(map.jacobian[row].every(Number.isNaN)).toBe(true);
      expect(map.outcomeRates[row]).toBeNaN();
    }
  });

  it.each(["dv", "dn"] as const)("rejects partial NaN and missing %s entries", (key) => {
    const state = club();
    const kin = rigidKinematicJacobian(state);
    kin[key][0][0] = Number.NaN;
    expect(() => evaluate(state, kin)).toThrow(RangeError);
    kin[key][0] = new Array(STATE_DIM);
    expect(() => evaluate(state, kin)).toThrow(RangeError);
    kin[key].pop();
    expect(() => evaluate(state, kin)).toThrow(RangeError);
  });

  it("refuses an unrepresentable speed before computing a Jacobian", () => {
    const state = club([Number.MAX_VALUE, -Number.MAX_VALUE, 0]);
    expect(() => evaluate(state, rigidKinematicJacobian(state))).toThrow(/speed.*finite/);
  });

  it("rejects overflow in an available fixed-time sensitivity", () => {
    const state = club();
    const kin = rigidKinematicJacobian(state);
    kin.dn[1][0] = 2 ** 1023;
    expect(() => evaluate(state, kin)).toThrow(/fixed.time/i);
  });

  it("rejects overflow confined to the projected speed row", () => {
    const state = club();
    const kin = rigidKinematicJacobian(state);
    kin.dv[1][0] = 2 ** 1023;
    const flow = constantTwistFlow(state);
    // The shift is finite and the rate is -2^1022, but Pi[0,1] = 2.
    flow[0] = 0.5;
    flow[1] = -0.25;
    expect(() => evaluate(state, kin, flow)).toThrow(/section/i);
  });

  it("checks rates on the central-difference path as well", () => {
    const state = club([0, -8, 0]);
    const flow = constantTwistFlow(state);
    // A transversal crossing with a lateral acceleration. The path rate in deg/s overflows.
    flow[1] = -Number.MAX_VALUE;
    flow[6] = Number.MAX_VALUE;
    expect(() => impactOutcomeMap(state, plane, DEFAULT_TARGET_FRAME, {
      flow: () => flow,
    })).toThrow(/rate/i);
  });

  it("rejects an overflowing rate even when projection cancels the large column", () => {
    const state = club();
    const kin = rigidKinematicJacobian(state);
    kin.dv[1][1] = 2 ** 1023;
    expect(() => evaluate(state, kin)).toThrow(/rate/i);
  });
});
