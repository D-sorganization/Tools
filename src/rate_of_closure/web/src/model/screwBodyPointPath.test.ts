import { describe, expect, it } from "vitest";

import tracerFixture from "./__fixtures__/screw_axis_tracer_v1.json";
import type { Vec3 } from "./screwAnalysis";
import { analyzeComTwistChecked, type ComTwistResultTs } from "./screwAxisKernel";
import { fixedScrewPointPath } from "./screwAxisReplay";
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

  it.each(["rounded-ratio-at-cutoff", "next-radius-above-cutoff"])("preserves the exact ratio for %s", (id) => {
    const item = tracerFixture.cases.find((entry) => entry.id === id)!;
    const twist = analyzeComTwistChecked(item.omega_rad_s as Vec3, item.v_cm_m_s as Vec3);
    expect(analyzeBodyPointPath(twist, item.tracer_radius_m).radialRatio).toBe(item.expected.radial_ratio);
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
    const tiny = analyzeComTwistChecked([0, 0, 1], [1e-200, 0, 0]);
    expect(() => analyzeBodyPointPath(tiny, 1e200)).toThrow(/overflow/);
  });
});

describe("Python validated_twist_state parity", () => {
  const screw = analyzeComTwistChecked([0, 0, 2], [0.4, 0, 1]);
  const invalid: [string, Partial<ComTwistResultTs>][] = [
    ["unknown kind", { kind: "other" as ComTwistResultTs["kind"] }],
    ["wrong distance", { offsetDM: 0.3 }],
    ["axial offset of the correct length", { offsetFromComM: [0, 0, 0.2] }],
    ["tilted unit axis", { axisHat: [0, 0.6, 0.8] }],
    ["nonunit direction", { axisHat: [0, 0, 2] }],
    ["sparse origin", { offsetFromComM: Array(3) as Vec3 }],
    ["unrepresentable length", { offsetFromComM: [1.4e308, 1.4e308, 0] }],
    ["nonfinite pitch", { pitchMPerRad: Infinity }],
    ["translation carrying pitch", { kind: "pure-translation" }],
  ];

  it.each(invalid)("refuses %s before classifying", (_, fields) => {
    expect(() => analyzeBodyPointPath({ ...screw, ...fields }, 0.1)).toThrow(RangeError);
  });

  it.each(invalid)("refuses %s even for an empty sweep", (_, fields) => {
    expect(() => fixedScrewPointPath({ ...screw, ...fields }, 0, [])).toThrow(RangeError);
  });

  it("accepts a perpendicular offset whose squared magnitude overflows", () => {
    const origin: Vec3 = [1e200, 1e200, 0];
    const large = { ...screw, offsetFromComM: origin, offsetDM: Math.hypot(...origin) };
    expect(analyzeBodyPointPath(large, large.offsetDM).curve).toBe("cycloid");
    expect(fixedScrewPointPath(large, 0, [0])).toEqual([origin]);
  });

  it("checks the direction even when no screw path is swept", () => {
    const translation = analyzeComTwistChecked([0, 0, 0], [1, 0, 0]);
    const rest = analyzeComTwistChecked([0, 0, 0], [0, 0, 0]);
    expect(() => analyzeBodyPointPath({ ...translation, axisHat: [0, 0, 0] }, 0)).toThrow(RangeError);
    expect(() => analyzeBodyPointPath({ ...rest, axisHat: [0, NaN, 0] }, 0)).toThrow(RangeError);
  });
});
