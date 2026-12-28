/** Exact impact-frame invariants supplement the hash-pinned outcome map (#6383). */
import { describe, expect, it } from "vitest";

import {
  BallPlaneEvent,
  ClubFaceSpec,
  EVENT_TOLERANCE_M,
  RigidClubState,
  TargetFrame,
  constantTwistFlow,
  impactOutcomeMap,
  type Vec3,
} from "./impactOutcomeMap";

const origin: Vec3 = [0, 0, 0];
const identity = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
// The 3-4-5 direction is representable even when its length exceeds float64.
const large: Vec3 = [1.2e308, 1.6e308, 0];
const unit: Vec3 = [0.6, 0.8, 0];

function clubAt(originM: Vec3, rotation = identity): RigidClubState {
  return new RigidClubState({
    originM, rotation, velocityMps: [3, 4, 0], angularVelocityRps: origin,
  });
}

describe("impact geometry across finite direction scales", () => {
  it("preserves signed plane distances and the event gradient", () => {
    const plane = new BallPlaneEvent(origin, large);
    expect(plane.value(clubAt([3, 4, 0]))).toBe(5);
    expect(plane.value(clubAt([-3, -4, 0]))).toBe(-5);
    expect(plane.gradient(clubAt(origin)).slice(0, 3)).toEqual(unit);
  });

  it("preserves the full event map when only the plane normal scale changes", () => {
    const evaluate = (normal: Vec3) => impactOutcomeMap(
      clubAt(origin), new BallPlaneEvent(origin, normal), new TargetFrame(),
      { flow: constantTwistFlow },
    );
    expect(evaluate(large)).toEqual(evaluate(unit));
  });

  it("retains both horizontal axes of the target frame", () => {
    const frame = new TargetFrame({ targetDir: large });
    expect(frame.components([1, 0, 0])).toEqual([0.6, -0.8, 0]);
    expect(() => new TargetFrame({ targetDir: large, up: unit })).toThrow(/orthogonal/);
  });

  it("requires a real orthonormal club basis even at large scales", () => {
    const face = new ClubFaceSpec({ normalBody: large, gripBody: [4, -3, 0] });
    expect(face.normalBody).toEqual(unit);
    expect(() => new ClubFaceSpec({ normalBody: large })).toThrow(/orthogonal/);
  });

  it("keeps the original absolute normal cutoff", () => {
    expect(() => new BallPlaneEvent(origin, [1e-10, 0, 0])).toThrow(/nonzero/);
    expect(new BallPlaneEvent(origin, [1e-9, 0, 0]).normal).toEqual([1, 0, 0]);
  });

  it("refuses a matrix whose orthogonality and determinant tests overflow", () => {
    const huge = Number.MAX_VALUE;
    const row = [huge, huge, huge];
    expect(() => clubAt(origin, [row, row, [huge, -huge, huge]])).toThrow(/proper rotation/);
  });

  it("rejects a missing rotation row at the contract boundary", () => {
    const sparse = identity.slice();
    delete sparse[1];
    expect(() => clubAt(origin, sparse)).toThrow(RangeError);
  });
});

function offsetClub(originM: Vec3, faceCenterBodyM: Vec3) {
  return new RigidClubState({
    ...clubAt(originM), faceSpec: new ClubFaceSpec({ faceCenterBodyM }),
  });
}

describe("ball-plane contact under changes of origin (#6383)", () => {
  it.each([-1, 1])("includes the translated boundary on side %i", (sign) => {
    const location: Vec3 = [2, 0, 0];
    const plane = new BallPlaneEvent(location, [1, 0, 0]);
    const gap = sign * EVENT_TOLERANCE_M;
    const state = offsetClub(location, [gap, 0, 0]);
    expect(() => impactOutcomeMap(state, plane, new TargetFrame(), {
      flow: constantTwistFlow,
    })).not.toThrow();
    expect(plane.value(state)).toBe(gap);
  });

  it.each([-1, 1])("rejects one binary64 step outside the boundary on side %i", (sign) => {
    const location: Vec3 = [1, 0, 0];
    const plane = new BallPlaneEvent(location, [1, 0, 0]);
    const gap = sign * (EVENT_TOLERANCE_M + 2 ** -72);
    const state = offsetClub(location, [gap, 0, 0]);
    expect(() => impactOutcomeMap(state, plane, new TargetFrame(), {
      flow: constantTwistFlow,
    })).toThrow(/not on the event/);
    expect(plane.value(state)).toBe(gap);
  });

  it("preserves a small plane offset when the lever cancels the origin", () => {
    const plane = new BallPlaneEvent([2 ** -60, 0, 0], [1, 0, 0]);
    expect(plane.value(offsetClub([1, 0, 0], [-1, 0, 0]))).toBe(-(2 ** -60));
  });

  it("retains a normal gap beside a large tangential displacement", () => {
    const plane = new BallPlaneEvent(origin, [1, 1, 0]);
    const span = 2 ** 36;
    const state = offsetClub([span, -span, 0], [0, -(2 ** -19), 0]);
    expect(plane.value(state)).toBe(-plane.normal[1] * 2 ** -19);
  });

  it("does not form an overflowing absolute face position", () => {
    const location: Vec3 = [Number.MAX_VALUE, 0, 0];
    const plane = new BallPlaneEvent(location, [1, 0, 0]);
    expect(plane.value(offsetClub(location, location))).toBe(Number.MAX_VALUE);
  });

  it("rejects an unrepresentable signed distance", () => {
    const plane = new BallPlaneEvent([-Number.MAX_VALUE, 0, 0], [1, 0, 0]);
    expect(() => plane.value(clubAt([Number.MAX_VALUE, 0, 0]))).toThrow(/distance/);
  });

  it("rounds halfway sums once to the even significand", () => {
    const plane = new BallPlaneEvent([1, 0, 0], [1, 0, 0]);
    const halfStep = 2 ** -53;
    expect(plane.value(offsetClub([2, 0, 0], [halfStep, 0, 0]))).toBe(1);
    expect(plane.value(offsetClub([2, 0, 0], [3 * halfStep, 0, 0]))).toBe(1 + 4 * halfStep);
  });

  it("rounds subnormal projections only after summing the components", () => {
    const plane = new BallPlaneEvent(origin, [1, 1, 0]);
    const tiny = Number.MIN_VALUE;
    expect(plane.value(clubAt([tiny, tiny, 0]))).toBe(tiny);
  });
});
