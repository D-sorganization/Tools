import { describe, expect, it } from "vitest";

import kernelFixture from "../model/__fixtures__/screw_axis_kernel_v1.json";
import type { Vec3 } from "../model/screwAnalysis";
import type { SimulationRunTs } from "../model/simulation";
import { screwPresentation } from "./screwPresentation";

const ATOL = kernelFixture.tolerance.absolute;
const times = kernelFixture.times_s;
const positions = kernelFixture.joint_positions_m as Vec3[][];
const expected = kernelFixture.expected;
const JOINTS = ["joint.shoulder", "joint.elbow", "joint.wrist"];

/** The Python-reference joint series, presented as a triple-pendulum swing. */
function fixtureRun(rows: Vec3[][] = positions): SimulationRunTs {
  const swing = rows.map((joints, index) => ({
    t: times[index],
    joints,
    position: joints[joints.length - 1],
    velocity: [0, 0, 0],
    angularVelocity: [0, 0, 0],
  }));
  return { sourceKind: "triple_pendulum", swing } as unknown as SimulationRunTs;
}

/** Playback time that the overlay maps onto sample `index`. */
const timeOf = (index: number): number =>
  (index / (times.length - 1)) * times[times.length - 1];

function expectClose(actual: readonly number[], wanted: readonly number[]): void {
  expect(actual).toHaveLength(wanted.length);
  wanted.forEach((value, axis) =>
    expect(Math.abs(actual[axis] - value)).toBeLessThanOrEqual(ATOL));
}

describe("swing screw overlay joint motion (#6391)", () => {
  it.each(times.map((_, index) => index))(
    "matches the Python reference for every joint at sample %i",
    (index) => {
      const run = fixtureRun();
      JOINTS.forEach((id, joint) => {
        const { motion, jointResidualMps } = screwPresentation(run, timeOf(index), id);
        expectClose(motion.angularVelocityRadS, expected.angular_velocity_rad_s[index][joint]);
        expectClose(motion.referenceVelocityMps, expected.contribution_m_s[index][joint]);
        expectClose([jointResidualMps!], [expected.residual_m_s[index]]);
      });
    },
  );

  it("rejects a non-finite pivot that would only surface as a NaN residual", () => {
    const rows = positions.map((row) => row.map((point): Vec3 => [...point]));
    rows[0][0][0] = Number.NaN;
    expect(() => screwPresentation(fixtureRun(rows), 0, "joint.wrist")).toThrow(/finite/);
  });
});
