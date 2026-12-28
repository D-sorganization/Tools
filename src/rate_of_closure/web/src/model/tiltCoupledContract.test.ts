import { describe, expect, it, vi } from "vitest";
import {
  ZERO_PLANE_TILTS, clubheadWorldState, effectiveInPlaneGravity, golfDefaultParams,
  simulateTiltCoupledPendulum, tiltCoupledDerivatives, tiltCoupledEnergy, tiltCoupledRk4Step,
  type TiltCoupledState,
} from "./doublePendulum";
import { GRAVITY_M_S2, type Vec3 } from "./impactPhysics";

const PARAMS = { ...golfDefaultParams(), rollInertia: 0.5, rollDamping: 0 };
const REST: TiltCoupledState = [0, 0, 0, 0, 0, 0];
const ZERO_G = [0, 0] as const;
const MAX = Number.MAX_VALUE;

describe("accelerating hub in a tilted plane (#6383)", () => {
  const tilts = { yawRad: 0, sideTiltRad: Math.PI / 6, forwardTiltRad: Math.PI / 6 };
  const freeFall: Vec3 = [0, -GRAVITY_M_S2, 0];

  it("cancels gravity exactly in the freely falling frame", () => {
    expect(effectiveInPlaneGravity(tilts, freeFall)).toEqual(ZERO_G);
  });

  it("keeps a released pendulum at rest relative to the falling hub", () => {
    const initial: TiltCoupledState = [0.5, -0.25, 0, 0, 0, 0];
    const step = tiltCoupledRk4Step(PARAMS, initial, 0, 1 / 64, {
      tilts, hubAccelerationAt: () => freeFall,
    });
    expect(step).toEqual(initial);
  });

  it("preserves a transverse acceleration smaller than one ulp of gravity", () => {
    const load = 2 ** -54;
    const angle = Math.PI / 4;
    const plane = { ...ZERO_PLANE_TILTS, forwardTiltRad: angle };
    const hub: Vec3 = [load, -GRAVITY_M_S2, 0];
    // Only the world x component remains. Its direction cosines are cos(f) and sin(f).
    expect(effectiveInPlaneGravity(plane, hub)).toEqual([
      -load * Math.cos(angle), -load * Math.sin(angle),
    ]);
  });

  it("retains a finite projection when the first two terms overflow before cancellation", () => {
    const angle = Math.PI / 4;
    const plane = { ...ZERO_PLANE_TILTS, sideTiltRad: angle, forwardTiltRad: angle };
    // Equal and opposite y and z loads are normal to this tilted plane.
    const [horizontal, up] = effectiveInPlaneGravity(plane, [-MAX, -MAX, MAX], 0);
    expect(horizontal / MAX).toBeCloseTo(Math.SQRT1_2, 15);
    expect(up / MAX).toBeCloseTo(Math.SQRT1_2, 15);
  });

  it("retains a finite projection when the vertical load exceeds binary64", () => {
    const upward = 2 ** 1023;
    const sideTiltRad = Math.PI / 3;
    const plane = { ...ZERO_PLANE_TILTS, sideTiltRad };
    const [horizontal, up] = effectiveInPlaneGravity(plane, [0, upward, 0], upward);
    expect(horizontal).toBe(0);
    expect(up).toBe(-2 * (upward * Math.cos(sideTiltRad)));
  });
});

describe("tilt-coupled pendulum numerical contract (#6383)", () => {
  it("retains exact axial motion with no planar forcing", () => {
    const state: TiltCoupledState = [0, 0, 1, 0, 0, 2];
    const step = tiltCoupledRk4Step(PARAMS, state, 0, 0.5, {
      gravity: 0, torqueAt: () => [0, 0, 2],
    });
    expect(step).toEqual([0, 0, 2.5, 0, 0, 4]);
    expect(tiltCoupledEnergy(PARAMS, step, ZERO_G)).toBe(4);
  });

  it("rejects a missing roll even on the zero-step path", () => {
    const state: TiltCoupledState = [...REST];
    Reflect.deleteProperty(state, "2");
    expect(() => simulateTiltCoupledPendulum(PARAMS, state, 0.01, 0)).toThrow(/state/);
  });

  it("does not interpret a sparse hub sample as stationary", () => {
    const hub: Vec3 = [0, 0, 0];
    Reflect.deleteProperty(hub, "1");
    expect(() => effectiveInPlaneGravity(ZERO_PLANE_TILTS, hub)).toThrow(/hub acceleration/);
  });

  it("refuses a missing axial torque", () => {
    const torque: Vec3 = [0, 0, 0];
    Reflect.deleteProperty(torque, "2");
    expect(() => tiltCoupledDerivatives(PARAMS, REST, ZERO_G, torque)).toThrow(/torques/);
  });

  it("refuses a missing gravity component before evaluating energy", () => {
    const gravity: [number, number] = [0, 0];
    Reflect.deleteProperty(gravity, "0");
    expect(() => tiltCoupledEnergy(PARAMS, REST, gravity)).toThrow(/in-plane gravity/);
  });

  it("rejects an unrepresentable gravity projection", () => {
    expect(() => effectiveInPlaneGravity(ZERO_PLANE_TILTS, [0, MAX, 0], MAX)).toThrow(RangeError);
  });

  it("rejects unrepresentable roll acceleration even with regular planar dynamics", () => {
    expect(() => tiltCoupledDerivatives(PARAMS, REST, ZERO_G, [0, 0, MAX])).toThrow(RangeError);
  });

  it("refuses to report infinite kinetic energy", () => {
    expect(() => tiltCoupledEnergy(PARAMS, [0, 0, 0, 0, 0, MAX], ZERO_G)).toThrow(RangeError);
  });

  it("rejects overflowing world kinematics", () => {
    const state: TiltCoupledState = [0, 0, 0, MAX, 0, 0];
    expect(() => clubheadWorldState(PARAMS, state, ZERO_PLANE_TILTS)).toThrow(RangeError);
  });

  it("rejects overflow confined to the final RK4 update", () => {
    // Only k4 has nonzero roll acceleration. The final rate would be 2 * MAX.
    const torqueAt = (time: number): Vec3 => [0, 0, time === 12 ? MAX / 2 : 0];
    expect(() => simulateTiltCoupledPendulum(PARAMS, REST, 12, 1, { gravity: 0, torqueAt }))
      .toThrow(RangeError);
  });

  it("rejects unrepresentable stage times before calling the forcing model", () => {
    const torqueAt = vi.fn((): Vec3 => [0, 0, 0]);
    expect(() => tiltCoupledRk4Step(PARAMS, REST, MAX, MAX, { torqueAt })).toThrow(RangeError);
    expect(torqueAt).not.toHaveBeenCalled();
  });
});

describe("absolute-link mass matrix parity with pendulum_invariant_gate (#6383)", () => {
  // Point masses at unit link tips give M = [[m1 + m2, m2 cos(q2)], [m2 cos(q2), m2]].
  const pointMasses = (m1: number, m2: number) => ({
    ...PARAMS, m1, m2, l1: 1, lc1: 1, l2: 1, lc2: 1, i1: m1, i2: m2, d1: 0, d2: 0,
  });
  const bent: TiltCoupledState = [0, Math.PI / 2, 0, 0, 0, 0];

  it("rejects the determinant floor but accepts twice the floor", () => {
    const params = pointMasses(1e-6, 1e-6);
    expect(() => tiltCoupledDerivatives(params, REST, ZERO_G)).toThrow(/mass matrix/);
    expect(tiltCoupledDerivatives(params, bent, ZERO_G)).toEqual(REST);
  });

  it("rejects ill-conditioned aligned links even at zero load", () => {
    const params = pointMasses(2 ** -26, 1);
    expect(() => tiltCoupledDerivatives(params, REST, ZERO_G)).toThrow(/mass matrix/);
    expect(tiltCoupledDerivatives(params, bent, ZERO_G)).toEqual(REST);
  });

  it("includes the condition ceiling and rejects the next unit of tip mass", () => {
    // At a right angle the eigenvalues are m1 + 1 and 1 in SI units.
    const ceiling = 1e8;
    expect(tiltCoupledDerivatives(pointMasses(ceiling - 1, 1), bent, ZERO_G)).toEqual(REST);
    expect(() => tiltCoupledDerivatives(pointMasses(ceiling, 1), bent, ZERO_G)).toThrow(/mass matrix/);
  });

  it("applies the condition limit in absolute link angles", () => {
    // Absolute condition ≈ 6.71e7. In wrist coordinates it exceeds 4e8.
    const mass = 2 ** -24;
    expect(tiltCoupledDerivatives(pointMasses(mass, 1), REST, ZERO_G, [mass, 0, 0]))
      .toEqual([0, 0, 0, 1, -2, 0]);
  });

  it("checks intermediate alignment even when the initial matrix passes", () => {
    const params = pointMasses(2 ** -26, 1);
    const state: TiltCoupledState = [0, -1 / 16, 0, 0, 4, 0];
    expect(() => tiltCoupledDerivatives(params, state, ZERO_G)).not.toThrow();
    // The second RK4 stage lands at q2 = -1/16 + (1/64) * 4 = 0.
    expect(() => tiltCoupledRk4Step(params, state, 0, 1 / 32, { gravity: 0 }))
      .toThrow(/mass matrix/);
  });

  it("refuses indefinite inertia even when the solve returns finite values", () => {
    const params = { ...pointMasses(1, 1), i2: 0.25 };
    expect(() => tiltCoupledDerivatives(params, REST, ZERO_G)).toThrow(/mass matrix/);
  });
});
