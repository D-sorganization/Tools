import { describe, expect, it } from "vitest";

import {
  UJ_SOURCE_CITATION,
  computeUniversalJointTransfer,
  evaluatePendulumTriad,
  sweepTransmissionCurve,
} from "./universalJointPendulum";

describe("universalJointPendulum (AffineDrift wrist-universal-joint parity)", () => {
  it("gives unity transmission and zero off-plane loss at 0 deg alignment", () => {
    const res = computeUniversalJointTransfer({
      jointAngleDeg: 0,
      inputRateRadS: 20,
      inputPhaseDeg: 37,
      inputTorqueNm: 5,
      axialInertiaRatio: 0.1,
    });
    expect(res.speedRatio).toBeCloseTo(1, 12);
    expect(res.outputRateRadS).toBeCloseTo(20, 12);
    expect(res.idealTorqueRatio).toBeCloseTo(1, 12);
    expect(res.outputTorqueNm).toBeCloseTo(5, 12);
    expect(res.offPlaneMomentumFraction).toBeCloseTo(0, 12);
    expect(res.coplanarMomentumFraction).toBeCloseTo(1, 12);
    expect(res.energyLossFraction).toBeCloseTo(0, 12);
  });

  it("matches AffineDrift Cardan speed and torque ratios at 30 deg bend", () => {
    const atZero = computeUniversalJointTransfer({
      jointAngleDeg: 30,
      inputRateRadS: 10,
      inputPhaseDeg: 0,
      inputTorqueNm: 4,
      axialInertiaRatio: 0.1,
    });
    expect(atZero.speedRatio).toBeCloseTo(0.8660254, 6);
    expect(atZero.idealTorqueRatio).toBeCloseTo(1.1547005, 6);
    expect(atZero.outputTorqueNm * atZero.outputRateRadS).toBeCloseTo(4 * 10, 9);

    const atNinety = computeUniversalJointTransfer({
      jointAngleDeg: 30,
      inputRateRadS: 10,
      inputPhaseDeg: 90,
      inputTorqueNm: 4,
      axialInertiaRatio: 0.1,
    });
    expect(atNinety.speedRatio).toBeCloseTo(1.1547005, 6);
    expect(atNinety.idealTorqueRatio).toBeCloseTo(0.8660254, 6);
    expect(atNinety.outputTorqueNm * atNinety.outputRateRadS).toBeCloseTo(4 * 10, 9);
  });

  it("quantifies off-plane angular momentum split and sin^2(delta) energy loss", () => {
    const at30 = computeUniversalJointTransfer({
      jointAngleDeg: 30,
      inputRateRadS: 15,
      inputPhaseDeg: 0,
      inputTorqueNm: 2,
      axialInertiaRatio: 0.1,
    });
    expect(at30.coplanarMomentumFraction).toBeCloseTo(Math.sqrt(3) / 2, 9);
    expect(at30.offPlaneMomentumFraction).toBeCloseTo(0.5, 9);
    expect(at30.energyLossFraction).toBeCloseTo(0.25, 9);
    expect(at30.coplanarEnergyFraction + at30.energyLossFraction).toBeCloseTo(1, 12);

    const at45 = computeUniversalJointTransfer({
      jointAngleDeg: 45,
      inputRateRadS: 15,
      inputPhaseDeg: 0,
      inputTorqueNm: 2,
      axialInertiaRatio: 0.1,
    });
    expect(at45.energyLossFraction).toBeCloseTo(0.5, 9);
    expect(at45.coplanarMomentumFraction).toBeCloseTo(Math.SQRT1_2, 9);
  });

  it("maintains orthonormal triad, zero constraint work, and I3=0 spherical limit", () => {
    const slender = evaluatePendulumTriad({
      outerAngleDeg: 35,
      innerAngleDeg: 28,
      outerRateRadS: 6,
      innerRateRadS: 4,
      axialInertiaRatio: 0,
    });
    const dotAB =
      slender.pinA[0] * slender.pinB[0] +
      slender.pinA[1] * slender.pinB[1] +
      slender.pinA[2] * slender.pinB[2];
    expect(dotAB).toBeCloseTo(0, 12);
    expect(slender.constraintPowerW).toBeCloseTo(0, 12);
    expect(slender.verticalMomentumRateNorm).toBeCloseTo(0, 12);

    const finite = evaluatePendulumTriad({
      outerAngleDeg: 35,
      innerAngleDeg: 28,
      outerRateRadS: 6,
      innerRateRadS: 4,
      axialInertiaRatio: 0.1,
    });
    expect(finite.constraintPowerW).toBeCloseTo(0, 12);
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
        axialInertiaRatio: 0.1,
      }),
    ).toThrow(RangeError);
    expect(() =>
      computeUniversalJointTransfer({
        jointAngleDeg: 89,
        inputRateRadS: 10,
        inputPhaseDeg: 0,
        inputTorqueNm: 1,
        axialInertiaRatio: 0.1,
      }),
    ).toThrow(RangeError);
    expect(() =>
      computeUniversalJointTransfer({
        jointAngleDeg: Number.NaN,
        inputRateRadS: 10,
        inputPhaseDeg: 0,
        inputTorqueNm: 1,
        axialInertiaRatio: 0.1,
      }),
    ).toThrow(RangeError);
  });

  it("cites the AffineDrift source explainer and UpstreamDrift tracking issue", () => {
    expect(UJ_SOURCE_CITATION.articlePath).toContain("wrist-universal-joint.qmd");
    expect(UJ_SOURCE_CITATION.trackingRef).toContain("UpstreamDrift#16735");
  });
});
