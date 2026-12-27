import { describe, expect, it, vi } from "vitest";

import stencil from "../model/__fixtures__/screw_joint_stencil_v1.json";
import kernelFixture from "../model/__fixtures__/screw_axis_kernel_v1.json";
import type { Vec3 } from "../model/screwAnalysis";
import type { SimulationRunTs } from "../model/simulation";
import { drawSwingScene } from "./swingSceneDraw";
import { nearestSwingIndex, screwPresentation } from "./screwPresentation";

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
        const { motion, jointResidualMps } = screwPresentation(run, times[index], id);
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

describe("screw playback on the shared uneven unit-link grid", () => {
  function unitLinkRun(): SimulationRunTs {
    const run = fixtureRun(stencil.joint_positions_m as Vec3[][]);
    run.swing.forEach((sample, index) => { sample.t = stencil.time_in_steps[index]; });
    run.impactTimeS = null;
    return { ...run, impactOutcome: { ...run.impactOutcome, candidateTimeS: 1 } };
  }

  it.each([
    [-1, 0], [0, 0], [0.5, 1], [1, 1], [2.25, 1], [2.5, 2], [4, 2], [8, 2],
  ])("selects the nearest recorded pose at %s s, taking the later tie", (time, index) => {
    const run = unitLinkRun();
    const joint = screwPresentation(run, time, "joint.shoulder");
    const club = screwPresentation(run, time, "club");
    expect(joint.motion.angularVelocityRadS[2]).toBe(stencil.omega_z_rad_per_step[index]);
    expect(joint.jointResidualMps).toBe(stencil.residual_m_per_step[index]);
    expect(club.motion.referencePointM).toEqual(run.swing[index].position);
  });

  it("distinguishes rounded gaps from an exact tie on a sparse millisecond grid", () => {
    const run = unitLinkRun();
    run.swing[1].t = 3 * 0.001;
    run.swing[2].t = 19 * 0.001;
    // In units of 2^-60 s the stored gaps are 9223372036854775 and 9223372036854776.
    expect(nearestSwingIndex(run, 0.011)).toBe(1);
    expect(nearestSwingIndex(run, 0.011000000000000001)).toBe(2);
  });

  it.each([
    [2 ** -55, 0.5, 1, 0],
    [-1, -0.5, -(2 ** -55), 1],
    [-1, -(2 ** -55), 1, 0],
    [-1, 0, 1, 1],
  ])("compares the exact distances between %s, %s and %s", (left, time, right, expectedIndex) => {
    const run = unitLinkRun();
    run.swing[0].t = left;
    run.swing[1].t = right;
    expect(nearestSwingIndex(run, time)).toBe(expectedIndex);
  });

  it("recovers the exact middle sample even when it precedes a quarter of the run", () => {
    const run = unitLinkRun();
    run.swing[2].t = 8;
    // The quadratic through (0,0), (1,1), (8,1) is t(9-t)/8.
    const joint = screwPresentation(run, 1, "joint.shoulder");
    expect(joint.motion.angularVelocityRadS[2]).toBe(7 / 8);
    expect(screwPresentation(run, 1, "club").motion.referencePointM).toEqual([0, 1, 0]);
  });

  it("draws the vertical link and its trail at the middle timestamp", () => {
    const arc = vi.fn();
    const lineTo = vi.fn();
    const context = {
      arc, lineTo, moveTo: vi.fn(), clearRect: vi.fn(), beginPath: vi.fn(),
      fill: vi.fn(), stroke: vi.fn(), fillText: vi.fn(),
    };
    const canvas = { width: 860, height: 480, getContext: () => context } as unknown as HTMLCanvasElement;
    const run = unitLinkRun();
    run.swing[2].t = 8;
    drawSwingScene(canvas, run, {
      time: 1, showBall: false, showGround: false, showCourse: false, showFlight: false,
      showSwingTrail: true, showScrew: false, screwEntityId: "club",
    });
    const [head, pivot] = arc.mock.calls;
    expect(head[0]).toBe(pivot[0]);
    expect(head[1]).toBeLessThan(pivot[1]);
    expect(lineTo.mock.calls).toEqual([head.slice(0, 2), head.slice(0, 2)]);
  });

  it("rejects an empty swing or nonfinite playback time", () => {
    const run = unitLinkRun();
    expect(() => screwPresentation(run, NaN, "club")).toThrow(/time/);
    expect(() => screwPresentation({ ...run, swing: [] }, 0, "club")).toThrow(/empty/);
  });

  it.each([NaN, Infinity, 0, 5])("rejects an invalid middle timestamp %s for the club", (time) => {
    const run = unitLinkRun();
    run.swing[1].t = time;
    expect(() => screwPresentation(run, 1, "club")).toThrow(/time/);
  });
});
