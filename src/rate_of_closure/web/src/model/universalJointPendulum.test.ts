import { describe, expect, it } from "vitest";

import {
  UJ_SOURCE_CITATION,
  computeUniversalJointTransfer,
  evaluatePendulumTriad,
  sweepTransmissionCurve,
  type Vec3,
} from "./universalJointPendulum";

describe("universalJointPendulum (AffineDrift wrist-universal-joint parity)", () => {
  it("gives unity transmission at 0 deg alignment", () => {
    const res = computeUniversalJointTransfer({
      jointAngleDeg: 0,
      inputRateRadS: 20,
      inputPhaseDeg: 37,
      inputTorqueNm: 5,
    });
    expect(res.speedRatio).toBeCloseTo(1, 12);
    expect(res.outputRateRadS).toBeCloseTo(20, 12);
    expect(res.idealTorqueRatio).toBeCloseTo(1, 12);
    expect(res.outputTorqueNm).toBeCloseTo(5, 12);
  });

  it("matches AffineDrift Cardan speed and torque ratios at 30 deg bend", () => {
    const atZero = computeUniversalJointTransfer({
      jointAngleDeg: 30,
      inputRateRadS: 10,
      inputPhaseDeg: 0,
      inputTorqueNm: 4,
    });
    expect(atZero.speedRatio).toBeCloseTo(0.8660254, 6);
    expect(atZero.idealTorqueRatio).toBeCloseTo(1.1547005, 6);
    expect(atZero.outputTorqueNm * atZero.outputRateRadS).toBeCloseTo(4 * 10, 9);

    const atNinety = computeUniversalJointTransfer({
      jointAngleDeg: 30,
      inputRateRadS: 10,
      inputPhaseDeg: 90,
      inputTorqueNm: 4,
    });
    expect(atNinety.speedRatio).toBeCloseTo(1.1547005, 6);
    expect(atNinety.idealTorqueRatio).toBeCloseTo(0.8660254, 6);
    expect(atNinety.outputTorqueNm * atNinety.outputRateRadS).toBeCloseTo(4 * 10, 9);
  });

  it("models the ideal Cardan coupling as lossless (no energy or momentum-loss claims)", () => {
    for (const jointAngleDeg of [0, 15, 30, 45, 60, 85]) {
      for (const inputPhaseDeg of [0, 20, 45, 90, 135, 210]) {
        const res = computeUniversalJointTransfer({
          jointAngleDeg,
          inputRateRadS: 15,
          inputPhaseDeg,
          inputTorqueNm: 2,
        });
        expect(res.outputTorqueNm * res.outputRateRadS).toBeCloseTo(2 * 15, 9);
        expect(res.idealTorqueRatio * res.speedRatio).toBeCloseTo(1, 12);
      }
    }
    const keys = Object.keys(
      computeUniversalJointTransfer({
        jointAngleDeg: 30,
        inputRateRadS: 15,
        inputPhaseDeg: 0,
        inputTorqueNm: 2,
      }),
    );
    for (const lossy of [
      "energyLossFraction",
      "coplanarEnergyFraction",
      "coplanarMomentumFraction",
      "offPlaneMomentumFraction",
    ]) {
      expect(keys).not.toContain(lossy);
    }
  });

  it("matches the torque-free reduced-equation constraint torque (review pins)", () => {
    for (const outerAngleDeg of [0, 30, 60]) {
      const res = evaluatePendulumTriad({
        outerAngleDeg,
        innerAngleDeg: 20,
        outerRateRadS: 1,
        innerRateRadS: 1,
        axialInertiaRatio: 0.1,
      });
      expect(res.constraintTorqueNorm).toBeCloseTo(0.12353, 4);
      expect(res.verticalMomentumRateNorm).toBeCloseTo(
        res.constraintTorqueNorm * Math.cos((outerAngleDeg * Math.PI) / 180),
        12,
      );
    }
  });

  it("agrees with a finite-difference I3 d(omega_3)/dt / cos(psi) check", () => {
    // Torque-free gimbal: phi is cyclic, so p_phi = phi' (I1 cos^2 psi + I3 sin^2 psi)
    // is conserved; omega_3 = phi' sin psi follows from psi alone.
    const ratio = 0.3;
    const deg = Math.PI / 180;
    const cases = [
      { outerAngleDeg: 10, innerAngleDeg: 35, outerRateRadS: 2.5, innerRateRadS: -1.2 },
      { outerAngleDeg: -40, innerAngleDeg: -15, outerRateRadS: -0.7, innerRateRadS: 3 },
      { outerAngleDeg: 70, innerAngleDeg: 60, outerRateRadS: 4, innerRateRadS: 0.9 },
    ];
    for (const state of cases) {
      const psi = state.innerAngleDeg * deg;
      const inertiaAboutA = (angle: number) =>
        Math.cos(angle) ** 2 + ratio * Math.sin(angle) ** 2;
      const momentum = state.outerRateRadS * inertiaAboutA(psi);
      const omega3 = (angle: number) => (momentum / inertiaAboutA(angle)) * Math.sin(angle);
      const step = 1e-5;
      const omega3Rate =
        (omega3(psi + state.innerRateRadS * step) - omega3(psi - state.innerRateRadS * step)) /
        (2 * step);
      const expected = (ratio * omega3Rate) / Math.cos(psi);
      const res = evaluatePendulumTriad({ ...state, axialInertiaRatio: ratio });
      expect(res.constraintTorqueNorm).toBeCloseTo(expected, 6);
      expect(res.axialSpinRadS).toBeCloseTo(omega3(psi), 12);
    }
  });

  it("maintains orthonormal triad, zero constraint work, and I3=0 spherical limit", () => {
    const slender = evaluatePendulumTriad({
      outerAngleDeg: 35,
      innerAngleDeg: 28,
      outerRateRadS: 6,
      innerRateRadS: 4,
      axialInertiaRatio: 0,
    });
    const dot = (left: Vec3, right: Vec3) =>
      left[0] * right[0] + left[1] * right[1] + left[2] * right[2];
    expect(dot(slender.pinA, slender.pinB)).toBeCloseTo(0, 12);
    // omega = phi' pinA + psi' pinB lies in the free plane, so the blocked-axis
    // constraint torque does no work for any state.
    const omega: Vec3 = [0, 1, 2].map(
      (axis) => 6 * slender.pinA[axis] + 4 * slender.pinB[axis],
    ) as unknown as Vec3;
    expect(dot(omega, slender.blockedAxisNc)).toBeCloseTo(0, 12);
    expect(slender.constraintTorqueNorm).toBeCloseTo(0, 12);
    expect(slender.verticalMomentumRateNorm).toBeCloseTo(0, 12);

    const finite = evaluatePendulumTriad({
      outerAngleDeg: 35,
      innerAngleDeg: 28,
      outerRateRadS: 6,
      innerRateRadS: 4,
      axialInertiaRatio: 0.1,
    });
    expect(Math.abs(finite.verticalMomentumRateNorm)).toBeGreaterThan(1e-3);
  });

  it("sweeps full 360-degree phase curve and enforces DbC bounds", () => {
    const curve = sweepTransmissionCurve(30, 10, 36);
    expect(curve.length).toBe(37);
    expect(curve[0].speedRatio).toBeCloseTo(0.8660254, 6);
    expect(curve[9].speedRatio).toBeCloseTo(1.1547005, 6);

    expect(() =>
      computeUniversalJointTransfer({
        jointAngleDeg: -1,
        inputRateRadS: 10,
        inputPhaseDeg: 0,
        inputTorqueNm: 1,
      }),
    ).toThrow(RangeError);
    expect(() =>
      computeUniversalJointTransfer({
        jointAngleDeg: 89,
        inputRateRadS: 10,
        inputPhaseDeg: 0,
        inputTorqueNm: 1,
      }),
    ).toThrow(RangeError);
    expect(() =>
      computeUniversalJointTransfer({
        jointAngleDeg: Number.NaN,
        inputRateRadS: 10,
        inputPhaseDeg: 0,
        inputTorqueNm: 1,
      }),
    ).toThrow(RangeError);
    expect(() =>
      evaluatePendulumTriad({
        outerAngleDeg: 0,
        innerAngleDeg: 20,
        outerRateRadS: 1,
        innerRateRadS: 1,
        axialInertiaRatio: 1.5,
      }),
    ).toThrow(RangeError);
  });

  it("cites the AffineDrift source explainer and UpstreamDrift tracking issue", () => {
    expect(UJ_SOURCE_CITATION.title).toBe(
      "Constraint Torques at the Wrist: Grip Geometry, Energy Transfer and Face Control",
    );
    expect(UJ_SOURCE_CITATION.articlePath).toContain("wrist-universal-joint.qmd");
    expect(UJ_SOURCE_CITATION.trackingRef).toContain("UpstreamDrift#16735");
  });
});
