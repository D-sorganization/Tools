import { describe, expect, it } from "vitest";

import goldenFixture from "./__fixtures__/screw_axis_golden_v1.json";
import kernelFixture from "./__fixtures__/screw_axis_kernel_v1.json";
import { jointMotionAt, type Twist6, type Vec3 } from "./screwAnalysis";
import {
  analyzeTwistChecked,
  gradient,
  jointMotionSeries,
  projectMotionChecked,
  requireSampleIndex,
  screwAxisLabReadout,
} from "./screwAxisKernel";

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
