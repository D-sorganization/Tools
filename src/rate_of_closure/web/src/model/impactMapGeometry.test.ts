/** Exact impact-frame invariants supplement the hash-pinned outcome map (#6383). */
import { describe, expect, it } from "vitest";

import {
  BallPlaneEvent,
  ClubFaceSpec,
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
