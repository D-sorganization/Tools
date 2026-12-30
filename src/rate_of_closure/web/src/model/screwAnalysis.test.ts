import { describe, expect, it } from "vitest";

import translations from "./__fixtures__/screw_translation_v1.json";
import { screwAxisLabReadout } from "./screwAxisKernel";
import {
  analyzeTwist,
  buildScrewGlyph,
  jointMotionAt,
  projectMotion,
  type Twist6,
  type Vec3,
} from "./screwAnalysis";

const closeVector = (actual: Vec3, expected: Vec3): void => {
  actual.forEach((value, index) => expect(value).toBeCloseTo(expected[index], 10));
};

describe("screw motion analysis", () => {
  it("reconstructs a finite screw at the named reference point", () => {
    const motion = analyzeTwist(
      [0, 0, 4, 0, 4, 0.5],
      [1, 0, 0],
    );

    expect(motion.kind).toBe("finite");
    closeVector(motion.axisDirection, [0, 0, 1]);
    closeVector(motion.axisPointM!, [0, 0, 0]);
    expect(motion.pitchMPerRad).toBeCloseTo(0.125, 12);
    closeVector(
      motion.orbitalVelocityMps.map((value, index) =>
        value + motion.axialVelocityMps[index]) as Vec3,
      motion.referenceVelocityMps,
    );
  });

  it("does not invent a finite axis for translation or rest", () => {
    const translation = analyzeTwist([0, 0, 0, 3, 4, 0], [0, 0, 0]);
    const stationary = analyzeTwist([0, 0, 0, 0, 0, 0], [0, 0, 0]);

    expect(translation.kind).toBe("translation");
    expect(translation.axisPointM).toBeNull();
    expect(stationary.kind).toBe("stationary");
    expect(stationary.axisPointM).toBeNull();
    expect(buildScrewGlyph(translation, 2)).toBeNull();
  });

  it.each(translations)("retains translation speed and direction for $id", (sample) => {
    const twist: Twist6 = [0, 0, 0, ...(sample.velocity_m_s as Vec3)];
    const { motion, glyph } = screwAxisLabReadout(twist, [0, 0, 0], 1);
    expect(motion.kind).toBe("translation");
    expect(motion.axisPointM).toBeNull();
    expect(glyph).toBeNull();
    expect(motion.axialSpeedMps).toBe(sample.speed_m_s);
    expect(motion.axisDirection).toEqual(sample.direction);
    expect(motion.axialVelocityMps).toEqual(sample.velocity_m_s);
  });

  it("does not infer pure translation from missing angular velocity", () => {
    const twist = new Array(6) as Twist6;
    twist[3] = 3;
    twist[4] = 4;
    twist[5] = 0;
    expect(() => analyzeTwist(twist, [0, 0, 0])).toThrow(/finite/);
  });

  it("rejects an unrepresentable speed in the underlying decomposition", () => {
    const max = Number.MAX_VALUE;
    expect(() => analyzeTwist([0, 0, 0, max, max, 0], [0, 0, 0])).toThrow(/speed/);
  });

  it("returns signed target, vertical, and lateral projections", () => {
    const projections = projectMotion(
      analyzeTwist([0, 0, 2, 4, -3, 1.5], [0, 0, 0]),
    );

    expect(projections.target.totalMps).toBeCloseTo(4);
    expect(projections.vertical.totalMps).toBeCloseTo(-3);
    expect(projections.lateral.totalMps).toBeCloseTo(1.5);
  });

  it.each([
    { shape: "sparse", point: new Array<number>(3) },
    { shape: "short", point: [1, 0] },
    { shape: "long", point: [1, 0, 0, 0] },
  ])("rejects a $shape reference vertex on the radius line", ({ point }) => {
    const motion = analyzeTwist([0, 0, 4, 0, 4, 0], [1, 0, 0]);
    const incomplete = { ...motion, referencePointM: point as Vec3 };
    expect(() => buildScrewGlyph(incomplete, 1)).toThrow(/glyph/);
  });

  it("builds bounded helix geometry around the finite axis", () => {
    const glyph = buildScrewGlyph(
      analyzeTwist([0, 0, 20, 5, 0, 2], [0, 0, 0]),
      2,
    );

    expect(glyph).not.toBeNull();
    expect(glyph!.axisLineM).toHaveLength(2);
    expect(glyph!.helixM).toHaveLength(96);
    expect(glyph!.handedness).toBe(1);
  });

  it("reconstructs endpoint velocity from planar revolute joints", () => {
    const times = Array.from({ length: 21 }, (_, index) => index * 0.001);
    const positions = times.map((time) => {
      const first = 2 * time;
      const second = -1.25 * time;
      const shoulder: Vec3 = [0, 0, 0];
      const wrist: Vec3 = [0.8 * Math.cos(first), 0.8 * Math.sin(first), 0];
      const head: Vec3 = [
        wrist[0] + 1.1 * Math.cos(second),
        wrist[1] + 1.1 * Math.sin(second),
        0,
      ];
      return [shoulder, wrist, head];
    });

    const result = jointMotionAt(
      times,
      positions,
      ["joint.shoulder", "joint.wrist"],
      10,
    );

    expect(result.contributionVelocityMps).toHaveLength(2);
    expect(result.reconstructionResidualMps).toBeLessThan(2e-5);
  });
});
