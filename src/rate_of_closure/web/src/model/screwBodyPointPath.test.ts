import { describe, expect, it } from "vitest";

import tracerFixture from "./__fixtures__/screw_axis_tracer_v1.json";
import type { Vec3 } from "./screwAnalysis";
import { analyzeComTwistChecked } from "./screwAxisKernel";
import { analyzeBodyPointPath } from "./screwBodyPointPath";

const ATOL = tracerFixture.tolerance.absolute;

function expectClose(actual: number | null, expected: number | null): void {
  if (actual === null || expected === null) expect(actual).toBe(expected);
  else expect(Math.abs(actual - expected)).toBeLessThanOrEqual(ATOL);
}

describe("analyzeBodyPointPath", () => {
  it.each(tracerFixture.cases)("matches the Python reference: $id", (item) => {
    const twist = analyzeComTwistChecked(item.omega_rad_s as Vec3, item.v_cm_m_s as Vec3);
    const path = analyzeBodyPointPath(twist, item.tracer_radius_m);
    expect(path.curve).toBe(item.expected.curve);
    expect(path.instantaneousMotion).toBe(item.expected.instantaneous_motion);
    expectClose(path.radialRatio, item.expected.radial_ratio);
    expectClose(path.axialRisePerRadM, item.expected.axial_rise_per_rad_m);
  });

  const screw = analyzeComTwistChecked([0, 0, 2], [0.4, 0, 1]);

  it.each([-1, Number.NaN, Number.POSITIVE_INFINITY])("refuses tracer radius %s", (radius) => {
    expect(() => analyzeBodyPointPath(screw, radius)).toThrow(/tracer radius/);
  });

  it.each([-1e-9, 1, Number.NaN])("refuses relative threshold %s", (epsRel) => {
    expect(() => analyzeBodyPointPath(screw, 0.2, epsRel)).toThrow(/epsRel/);
  });

  it("refuses a twist whose offset or pitch contradicts its kind", () => {
    expect(() => analyzeBodyPointPath({ ...screw, offsetDM: Number.NaN }, 0.2)).toThrow(/twist/);
    expect(() => analyzeBodyPointPath({ ...screw, pitchMPerRad: null }, 0.2)).toThrow(/twist/);
    const resting = analyzeComTwistChecked([0, 0, 0], [0, 0, 0]);
    expect(() => analyzeBodyPointPath({ ...resting, pitchMPerRad: 1 }, 0.2)).toThrow(/twist/);
  });

  it("refuses a ratio float64 cannot hold", () => {
    expect(() => analyzeBodyPointPath({ ...screw, offsetDM: 1e-200 }, 1e200)).toThrow(/overflow/);
  });
});
