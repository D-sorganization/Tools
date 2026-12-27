import { describe, expect, it } from "vitest";

import goldenFixture from "./__fixtures__/screw_axis_golden_v1.json";
import kernelFixture from "./__fixtures__/screw_axis_kernel_v1.json";
import stencil from "./__fixtures__/screw_joint_stencil_v1.json";
import subnormalCases from "./__fixtures__/screw_subnormal_v1.json";
import thresholdCases from "./__fixtures__/screw_thresholds_v1.json";
import { jointMotionAt, type Twist6, type Vec3 } from "./screwAnalysis";
import {
  analyzeComTwistChecked,
  analyzeTwistChecked,
  assertAcyclicPayload,
  gradient,
  jointMotionAtSample,
  jointMotionSeries,
  projectMotionChecked,
  requireSampleIndex,
  resolveScrewThresholds,
  screwAxisLabReadout,
} from "./screwAxisKernel";
import { requirePathGeometry } from "./screwPathContract";

const ATOL = kernelFixture.tolerance.absolute;
const times = kernelFixture.times_s;
const positions = kernelFixture.joint_positions_m as Vec3[][];
const ids = kernelFixture.joint_ids;

function close(actual: unknown, expected: unknown): void {
  if (Array.isArray(expected)) {
    const values = actual as unknown[];
    expect(values).toHaveLength(expected.length);
    expected.forEach((item, index) => close(values[index], item));
    return;
  }
  expect(Math.abs((actual as number) - (expected as number))).toBeLessThanOrEqual(ATOL);
}

describe("screw axis kernel joint series (fixes 1-2)", () => {
  it("matches the Python reference at every sample, endpoints included", () => {
    const series = jointMotionSeries(times, positions, ids);
    const expected = kernelFixture.expected;
    close(series.angularVelocityRadS, expected.angular_velocity_rad_s);
    close(series.contributionVelocityMps, expected.contribution_m_s);
    close(series.endpointVelocityMps, expected.endpoint_velocity_m_s);
    close(series.reconstructionResidualMps, expected.residual_m_s);
  });

  it.each(stencil.step_exponents)("matches the exact unit link at step 2^%s", (power) => {
    const step = 2 ** power;
    const series = jointMotionSeries(
      stencil.time_in_steps.map((time) => time * step),
      stencil.joint_positions_m as Vec3[][],
      ["pin"],
    );
    expect(series.angularVelocityRadS.map(([omega]) => omega[2])).toEqual(
      stencil.omega_z_rad_per_step.map((rate) => rate / step),
    );
    expect(series.reconstructionResidualMps).toEqual(
      stencil.residual_m_per_step.map((speed) => speed / step),
    );
  });

  it("differs from the legacy secant where the audit found divergence", () => {
    const series = jointMotionSeries(times, positions, ids);
    const last = times.length - 1;
    for (const index of [0, 2, last]) {
      const legacy = jointMotionAt(times, positions, ids, index);
      const gap = Math.max(...legacy.endpointVelocityMps.map((v, k) =>
        Math.abs(v - series.endpointVelocityMps[index][k])));
      expect(gap).toBeGreaterThan(1e-6);
    }
  });

  it("is exact for a quadratic on non-uniform samples", () => {
    const t = [0, 0.1, 0.25, 0.3, 0.6];
    const values = t.map((x): Vec3 => [x * x, 3 * x, -2 * x * x + x]);
    gradient(values, t).forEach((d, i) => close(d, [2 * t[i], 3, -4 * t[i] + 1]));
  });

  // The three-point formula has finite slopes even when the cube of dt
  // overflows or underflows float64. Powers of two keep these fixtures exact.
  it.each([2 ** 360, 2 ** -360])("preserves constant velocity at spacing %s", (step) => {
    for (const last of [2, 4]) {
      const grid = [0, step, last * step];
      const path = grid.map((time): Vec3 => [time, -2 * time, 3 * time]);
      expect(gradient(path, grid)).toEqual(grid.map(() => [1, -2, 3]));
    }
  });

  it.each([2 ** 360, 2 ** -360])("differentiates a scaled quadratic at spacing %s", (step) => {
    const grid = [0, step, 4 * step];
    const path = grid.map((time): Vec3 => [time * time, 0, 0]);
    expect(gradient(path, grid)).toEqual(grid.map((time) => [2 * time, 0, 0]));
  });

  it("refuses a non-representable interval instead of reporting zero motion", () => {
    const grid = [-Number.MAX_VALUE, Number.MAX_VALUE / 2, Number.MAX_VALUE];
    expect(() => gradient([[0, 0, 0], [1, 0, 0], [2, 0, 0]], grid)).toThrow(/finite/);
  });

  it("fails closed if a nonzero interpolation weight rounds to zero", () => {
    // The first derivative is approximately -2^-800, representable even
    // though the weight on the second secant is smaller than 2^-1074.
    const grid = [0, 2 ** -600, 2 ** 600];
    expect(() => gradient([[0, 0, 0], [0, 0, 0], [2 ** 1000, 0, 0]], grid)).toThrow(/weight/);
  });

  it("rejects missing samples before evaluating the stencil", () => {
    expect(() => gradient(new Array<Vec3>(times.length), times)).toThrow(RangeError);
  });
});

describe("screw axis kernel contracts (fixes 3-7)", () => {
  it("rejects non-finite positions and times", () => {
    const bad = positions.map((row) => row.map((p) => [...p] as Vec3));
    bad[1][2][0] = Number.NaN;
    expect(() => jointMotionSeries(times, bad, ids)).toThrow(/finite/);
    expect(() => jointMotionSeries([0, Number.POSITIVE_INFINITY, 2, 3, 4, 5], positions, ids))
      .toThrow(/finite/);
  });

  it("rejects duplicate joint IDs", () => {
    expect(() => jointMotionSeries(times, positions, ["a", "b", "a"])).toThrow(/unique/);
  });

  it.each([
    { names: "abc" },
    { names: ["shoulder", "  ", "wrist"] },
    { names: ["shoulder", false, "wrist"] },
    { names: Object.assign(new Array<string>(3), { 0: "shoulder", 2: "wrist" }) },
  ])("rejects malformed joint names in series and playback ($names)", ({ names }) => {
    const malformed = names as unknown as string[];
    expect(() => jointMotionSeries(times, positions, malformed)).toThrow(/joint IDs/);
    expect(() => jointMotionAtSample(times, positions, malformed, 1)).toThrow(/joint IDs/);
  });

  it("rejects blank projection names", () => {
    const motion = analyzeTwistChecked([0, 0, 4, 0, 4, 0.5], [1, 0, 0]);
    expect(() => projectMotionChecked(motion, { " ": [1, 0, 0] })).toThrow(/nonempty/);
    expect(Object.keys(projectMotionChecked(motion))).toEqual(["target", "vertical", "lateral"]);
  });

  it("enforces the reconstruction postcondition", () => {
    // A rate of 1e-5 rad/s against 1e9 m/s loses the axial split to rounding.
    expect(() => analyzeTwistChecked([1e-5, 1e-5, 0, 1e9, -3e9, 7e8], [0, 0, 0]))
      .toThrow(/reconstruct/);
  });

  it("fails closed when the twist decomposition overflows (review 6416165810 #1)", () => {
    // |omega|^2 overflows to Infinity, so the axis point and radius become NaN.
    expect(() => analyzeTwistChecked([1e200, 0, 0, 0, 1, 0], [0, 0, 0])).toThrow(/finite/);
    expect(() => screwAxisLabReadout([1e200, 0, 0, 0, 1, 0], [0, 0, 0], 1)).toThrow(/finite/);
  });

  it("fails closed when joint segment lengths overflow (review 6416165810 #2)", () => {
    const huge = positions.map((row) => row.map((p) => p.map((v) => v * 1e160) as Vec3));
    expect(() => jointMotionSeries(times, huge, ids)).toThrow(/finite/);
  });

  it("validates direct gradient inputs (review 6416165810 #3)", () => {
    const values: Vec3[] = [[0, 0, 0], [1, 1, 1], [2, 2, 2]];
    expect(() => gradient(values, [0, 0, 1])).toThrow(/strictly increasing/);
    expect(() => gradient(values, [0, Number.NaN, 1])).toThrow(/finite/);
    expect(() => gradient([[0, 0, 0], [Number.POSITIVE_INFINITY, 1, 1], [2, 2, 2]], [0, 1, 2]))
      .toThrow(/finite/);
    expect(() => gradient([[0, 0, 0], [1e308, 0, 0], [-1e308, 0, 0]], [0, 1e-300, 2e-300]))
      .toThrow(/finite/);
  });

  it("requires an in-range integer sample index", () => {
    expect(requireSampleIndex(3, 6)).toBe(3);
    for (const bad of [-1, 6, 2.5, Number.NaN]) {
      expect(() => requireSampleIndex(bad, 6)).toThrow(/integer/);
    }
  });
});

describe("COM twist 3-state contract (#6393 slice)", () => {
  it("football/frisbee presets, pitch vs lead, axodes", () => {
    const fx = kernelFixture as unknown as {
      presets: Record<string, { omega_rad_s: Vec3; v_cm_m_s: Vec3 }>;
    };
    const fb = analyzeComTwistChecked(fx.presets.football.omega_rad_s, fx.presets.football.v_cm_m_s);
    expect(fb.kind).toBe("screw"); expect(fb.pitchMPerRad).toBeCloseTo(0.3154, 3);
    expect(fb.leadMPerTurn).toBeCloseTo(1.9815, 3); expect(fb.offsetDM * 100).toBeCloseTo(4.43, 1);
    expect(fb.movingAxode).toBe("cylindrical"); expect(fb.bodyPointCurve).toBe("3d-trochoid");
    const fr = analyzeComTwistChecked(fx.presets.frisbee.omega_rad_s, fx.presets.frisbee.v_cm_m_s);
    expect(fr.pitchMPerRad).toBeCloseTo(0.0177, 3); expect(fr.offsetDM * 100).toBeCloseTo(20.18, 1);
  });

  it("scale-aware pure-translation/at-rest emit no pitch", () => {
    const cfg = { lengthScaleM: 0.25, epsOmegaAbs: 1e-9, epsVAbs: 1e-9, epsRel: 1e-7 };
    const trans = analyzeComTwistChecked([0, 0, 5e-6], [25, 0, 0], cfg);
    expect(trans.kind).toBe("pure-translation");
    expect(trans.pitchMPerRad).toBeNull();
    expect(analyzeComTwistChecked([0, 0, 1e-12], [0, -1e-12, 0], cfg).kind).toBe("at-rest");
  });

  it("rejects boolean/cyclic/non-finite runtime inputs", () => {
    expect(() => analyzeComTwistChecked([true as unknown as number, 0, 1], [1, 0, 0])).toThrow(RangeError);
    expect(() => analyzeTwistChecked([true as unknown as number, 0, 0, 0, 0, 0], [0, 0, 0])).toThrow(RangeError);
    const cyclic: Record<string, unknown> = {};
    cyclic.self = cyclic;
    expect(() => assertAcyclicPayload(cyclic)).toThrow(/CYCLIC_PAYLOAD/);
  });
});

describe("review 03:51Z overflow/wrong-type hardening (#6393)", () => {
  it("fails closed on computed-output overflow (lead)", () => {
    const cfg = { lengthScaleM: 1, epsOmegaAbs: 1e-155, epsVAbs: 1e-9, epsRel: 0 };
    expect(() => analyzeComTwistChecked([1e-154, 0, 0], [5e153, 0, 0], cfg)).toThrow(RangeError);
  });

  it("fails closed on derived-threshold overflow", () => {
    expect(() => analyzeComTwistChecked([1, 0, 0], [1e150, 0, 0],
      { lengthScaleM: 1e-200, epsOmegaAbs: 1e-9, epsVAbs: 1e-9, epsRel: 0.5 })).toThrow(RangeError);
    expect(() => analyzeComTwistChecked([1e150, 0, 0], [10, 0, 0],
      { lengthScaleM: 1e200, epsOmegaAbs: 1e160, epsVAbs: 1e-9, epsRel: 0.5 })).toThrow(RangeError);
  });

  it("never emits Inf/NaN for large magnitudes", () => {
    try {
      const res = analyzeComTwistChecked([1e-100, 0, 0], [0, 1e100, 0],
        { lengthScaleM: 1, epsOmegaAbs: 1e-101, epsVAbs: 1e-9, epsRel: 0 });
      expect(Number.isFinite(res.offsetDM)).toBe(true);
      expect(res.offsetFromComM.every((c) => Number.isFinite(c))).toBe(true);
    } catch (e) {
      expect(e).toBeInstanceOf(RangeError);
    }
  });

  it("rejects NaN/Infinity/sparse/null/string/bad-arity vectors with RangeError", () => {
    const sparse = new Array(3) as unknown as Vec3;
    sparse[0] = 1; sparse[2] = 3;
    const bads: unknown[] = [
      [Number.NaN, 0, 1], [Number.POSITIVE_INFINITY, 0, 1], [0, 0, Number.NEGATIVE_INFINITY],
      sparse, null, undefined, "123", ["1", 0, 1], [1, 2], [true, 0, 1],
    ];
    for (const bad of bads) {
      expect(() => analyzeComTwistChecked(bad as Vec3, [1, 0, 0])).toThrow(RangeError);
      expect(() => analyzeComTwistChecked([1, 0, 0], bad as Vec3)).toThrow(RangeError);
      expect(() => analyzeTwistChecked([0, 0, 1, 0, 0, 0], bad as Vec3)).toThrow(RangeError);
    }
    expect(() => analyzeTwistChecked("123456" as unknown as Twist6, [0, 0, 0])).toThrow(RangeError);
    expect(() => analyzeTwistChecked(null as unknown as Twist6, [0, 0, 0])).toThrow(RangeError);
    const sparseTwist = new Array(6) as unknown as Twist6;
    sparseTwist[0] = 1;
    expect(() => analyzeTwistChecked(sparseTwist, [0, 0, 0])).toThrow(RangeError);
  });

  it("rejects null/wrong-type thresholds with RangeError", () => {
    for (const bad of [null, "x", 123, [1, 2]]) {
      expect(() => analyzeComTwistChecked([1, 0, 0], [0, 1, 0],
        bad as unknown as Parameters<typeof analyzeComTwistChecked>[2])).toThrow(RangeError);
    }
    expect(() => analyzeComTwistChecked([1, 0, 0], [0, 1, 0],
      { lengthScaleM: Number.NaN, epsOmegaAbs: 1e-9, epsVAbs: 1e-9, epsRel: 0 })).toThrow(RangeError);
  });

  it("assertAcyclicPayload validates maxDepth and depth", () => {
    for (const bad of [Number.NaN, -1, 1.5, true, "16", Number.POSITIVE_INFINITY]) {
      expect(() => assertAcyclicPayload({}, bad as unknown as number)).toThrow(RangeError);
    }
    let deep: unknown = 1;
    for (let i = 0; i < 20; i += 1) deep = [deep];
    expect(() => assertAcyclicPayload(deep, 16)).toThrow(/MAX_DEPTH_EXCEEDED/);
    expect(() => assertAcyclicPayload(deep, 25)).not.toThrow();
  });
});

describe("screw axis lab readout", () => {
  it("agrees with the shared golden fixture", () => {
    for (const testCase of goldenFixture.twist_cases) {
      const readout = screwAxisLabReadout(
        testCase.twist as Twist6,
        testCase.reference_m as Vec3,
        goldenFixture.glyph_scene_extent_m,
      );
      expect(readout.motion.kind).toBe(testCase.expected.kind);
      close(readout.motion.angularRateRadS, testCase.expected.angular_rate_rad_s);
      expect(readout.glyph === null).toBe(testCase.glyph === null);
    }
  });
});

describe("COM threshold parity with the Python kernel (#6391)", () => {
  it.each(thresholdCases)("keeps the exact cutoff at $name", (sample) => {
    const config = {
      lengthScaleM: sample.length_m, epsRel: sample.eps_rel,
      epsOmegaAbs: sample.abs_floor, epsVAbs: sample.abs_floor,
    };
    const spin: Vec3 = [0, 0, sample.omega_rad_s];
    const velocity: Vec3 = [sample.speed_m_s, 0, 0];
    expect(resolveScrewThresholds(spin, velocity, config)).toEqual({
      epsOmegaRadS: sample.eps_omega_rad_s, epsVMps: sample.eps_v_m_s,
    });
    const result = analyzeComTwistChecked(spin, velocity, config);
    expect(result.kind).toBe(sample.kind);
    expect(result.bodyPointCurve).toBe(sample.curve);
  });

  it.each([-1, 1, 2])("rejects epsRel=%s in the displayed thresholds too", (epsRel) => {
    const config = { lengthScaleM: 1, epsOmegaAbs: 1e-9, epsVAbs: 1e-9, epsRel };
    expect(() => resolveScrewThresholds([0, 0, 1], [1, 0, 0], config)).toThrow(RangeError);
  });
});

describe("subnormal COM geometry (#6391)", () => {
  const quantum = Number.MIN_VALUE;
  const config = { lengthScaleM: 1, epsOmegaAbs: quantum, epsVAbs: quantum, epsRel: 0 };
  const scaled = (values: number[]): Vec3 => values.map((value) => value * quantum) as Vec3;

  it.each(subnormalCases)("preserves $name at the smallest binary scale", (sample) => {
    const { omega, velocity } = sample;
    const result = analyzeComTwistChecked(scaled(omega), scaled(velocity), config);
    const direction = omega.some(Boolean) ? omega : velocity;
    expect(result.kind).toBe(sample.kind);
    expect(result.pitchMPerRad).toBe(sample.pitch);
    expect(result.offsetFromComM).toEqual(sample.offset);
    expect(result.axisHat).toEqual(direction.map((value) => value / Math.hypot(...direction)));
    expect(requirePathGeometry(result, 0)).toBe(0);
    expect(result.vParallelMps.map((v, i) => v + result.axisTranslationVPerpMps[i]))
      .toEqual(scaled(velocity));
  });

  it.each([1, 2 ** 300])("rejects an unrepresentable offset at speed %s", (speed) => {
    expect(() => analyzeComTwistChecked([2 * quantum, 0, 0], [0, speed, 0], config))
      .toThrow(/overflow/);
  });
});
