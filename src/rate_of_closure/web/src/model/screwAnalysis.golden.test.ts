/**
 * Golden parity for the shared screw-axis fixture (#6392).
 *
 * The Python suite tests/rate_of_closure/test_screw_axis_golden.py recomputes
 * the same cases, so a convention drift in either kernel fails.
 */
import { describe, expect, it } from "vitest";

import fixture from "./__fixtures__/screw_axis_golden_v1.json";
import projections from "./__fixtures__/screw_projection_v1.json";
import { projectMotionChecked } from "./screwAxisKernel";
import {
  analyzeTwist,
  buildScrewGlyph,
  jointMotionAt,
  projectMotion,
  type Twist6,
  type Vec3,
} from "./screwAnalysis";

const ATOL = fixture.tolerance.absolute;

function close(actual: unknown, expected: unknown): void {
  if (expected === null) {
    expect(actual).toBeNull();
    return;
  }
  if (Array.isArray(expected)) {
    expect(Array.isArray(actual)).toBe(true);
    const values = actual as unknown[];
    expect(values).toHaveLength(expected.length);
    expected.forEach((item, index) => close(values[index], item));
    return;
  }
  expect(Math.abs((actual as number) - (expected as number))).toBeLessThanOrEqual(ATOL);
}

describe("screw-axis golden fixture", () => {
  it.each(projections.cases)("preserves signed projection along $id", (sample) => {
    const motion = analyzeTwist(projections.twist as Twist6, projections.reference_m as Vec3);
    const { probe } = projectMotionChecked(motion, { probe: sample.raw as Vec3 });
    expect(probe.direction).toEqual(sample.unit);
    expect([probe.totalMps, probe.orbitalMps, probe.axialMps]).toEqual(sample.total_orbital_axial_m_s);
  });

  it("rejects unrepresentable signed velocity", () => {
    const motion = analyzeTwist([0, 0, 0, 0, 0, 0], [0, 0, 0]);
    motion.referenceVelocityMps = [Number.MAX_VALUE, Number.MAX_VALUE, Number.MAX_VALUE];
    expect(() => projectMotionChecked(motion, { probe: [1, 1, 1] })).toThrow(/projection/);
  });

  it("rejects holes in projection directions", () => {
    const motion = analyzeTwist([0, 0, 0, 0, 0, 0], [0, 0, 0]);
    const sparse = Array(3) as Vec3;
    sparse[0] = 1;
    expect(() => projectMotionChecked(motion, { probe: sparse })).toThrow(/finite/);
  });

  it("pins the shared app-frame convention", () => {
    expect(fixture.schema).toBe("rate-of-closure/screw-axis-golden/v1");
    expect(fixture.convention.axes).toEqual({ x: "target", y: "up", z: "right_of_target" });
    expect(fixture.convention.linear_term).toBe("velocity_of_reference_point");
  });

  it.each(fixture.twist_cases.map((c) => [c.id, c] as const))("twist %s", (_, testCase) => {
    const motion = analyzeTwist(testCase.twist as Twist6, testCase.reference_m as Vec3);
    const expected = testCase.expected;
    expect(motion.kind).toBe(expected.kind);
    close(motion.axisDirection, expected.axis_direction);
    close(motion.axisPointM, expected.axis_point_m);
    close(motion.pitchMPerRad, expected.pitch_m_rad);
    close(motion.angularRateRadS, expected.angular_rate_rad_s);
    close(motion.axialSpeedMps, expected.axial_speed_m_s);
    close(motion.radiusM, expected.radius_m);
    close(motion.orbitalVelocityMps, expected.orbital_velocity_m_s);
    close(motion.axialVelocityMps, expected.axial_velocity_m_s);
    const projections = testCase.projections as Record<string, number[]>;
    for (const [name, projection] of Object.entries(projectMotion(motion))) {
      close([projection.totalMps, projection.orbitalMps, projection.axialMps], projections[name]);
    }
    const glyph = buildScrewGlyph(motion, fixture.glyph_scene_extent_m);
    if (testCase.glyph === null) {
      expect(glyph).toBeNull();
      return;
    }
    expect(glyph).not.toBeNull();
    expect(glyph!.handedness).toBe(testCase.glyph.handedness);
    close(glyph!.axisLineM, testCase.glyph.axis_line_m);
    close(glyph!.radiusLineM, testCase.glyph.radius_line_m);
    close([glyph!.helixM[0], glyph!.helixM[glyph!.helixM.length - 1]], testCase.glyph.helix_ends_m);
  });

  it.each(fixture.joint_cases.map((c) => [c.id, c] as const))("joint %s", (_, testCase) => {
    const result = jointMotionAt(
      testCase.times_s,
      testCase.joint_positions_m as Vec3[][],
      testCase.joint_ids,
      testCase.index,
    );
    close(result.angularVelocityRadS, testCase.expected.angular_velocity_rad_s);
    close(result.contributionVelocityMps, testCase.expected.contribution_m_s);
    close(result.endpointVelocityMps, testCase.expected.endpoint_velocity_m_s);
    close(result.reconstructionResidualMps, testCase.expected.residual_m_s);
  });
});
