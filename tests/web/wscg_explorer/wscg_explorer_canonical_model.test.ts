import { describe, expect, it } from "vitest";
import { WscgContractError, type Vec3 } from "../../../src/web/wscg_explorer/contracts";
import {
  WSCG_ACTUATOR_IDS,
  WSCG_CANONICAL_MODEL,
  validateCanonicalModel,
} from "../../../src/web/wscg_explorer/a2_canonical_model";
import { closureResidual, worldPoints } from "../../../src/web/wscg_explorer/a2_kinematics";
import {
  actuatorTorques,
  assembleInitialState,
  simulateCanonicalSwing,
  springAndLimitTorques,
} from "../../../src/web/wscg_explorer/a2_dynamics";

// Model OUTPUT from workbooks/ZeroTorqueCFCompilation.xlsx "Base Case Raw Data" (world, m).
// Used only to verify that the TypeScript joint tree reproduces the submitted model; never an input.
const BASE_CASE = [
  { t: 0, mp: [-0.36425, -0.31514, 0.74552], ch: [0.58857, 0.06852, 1.12918], ls: [-0.01667, -0.71311, 0.34755], le: [-0.1915, -0.53656, 0.5241], rs: [0.11481, -0.36614, 0.69452], re: [-0.12184, -0.50198, 0.55868] },
  { t: 0.04947206819690986, mp: [-0.36053, -0.31131, 0.74935], ch: [0.61266, 0.04202, 1.10268] },
  { t: 0.10178316766268941, mp: [-0.46399, -0.44661, 0.61405], ch: [0.23849, 0.14623, 1.2069] },
  { t: 0.15218316766268936, mp: [-0.41997, -0.72304, 0.33762], ch: [-0.71549, 0.02338, 1.08404] },
  { t: 0.2025831676626893, mp: [-0.04407, -0.9098, 0.15086], ch: [-1.0807, -1.16638, -0.10572] },
  { t: 0.24917957179383507, mp: [0.38899, -0.82905, 0.23161], ch: [1.04258, -1.45283, -0.39217] },
  { t: 0.28, mp: [0.59617, -0.6085, 0.45216], ch: [1.67755, -0.48283, 0.57783] },
] as const;

const DEG = Math.PI / 180;

function inPlaneGap(a: Vec3, b: readonly number[]): number {
  const { e1, e2 } = WSCG_CANONICAL_MODEL.plane;
  const d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
  return Math.hypot(d[0] * e1[0] + d[1] * e1[1] + d[2] * e1[2], d[0] * e2[0] + d[1] * e2[1] + d[2] * e2[2]);
}

describe("Tools#6390 canonical WSCG joint tree (submitted XML, 10 torque actuators)", () => {
  it("declares exactly the 10 XML torque actuators, an unactuated flexible shaft and a world-fixed pivot", () => {
    expect(() => validateCanonicalModel(WSCG_CANONICAL_MODEL)).not.toThrow();
    expect([...WSCG_ACTUATOR_IDS]).toEqual([
      "hip", "torso", "left_scapula", "left_shoulder", "left_elbow", "left_wrist",
      "right_scapula", "right_shoulder", "right_elbow", "right_wrist",
    ]);
    expect(WSCG_CANONICAL_MODEL.root).toEqual({ name: "pivot_mount", fixed_to_world: true });
    expect(WSCG_CANONICAL_MODEL.shaft.stiffness_n_m_per_rad).toEqual([1500, 1500, 1500, 900, 900, 900, 900, 900, 150, 150, 150]);
    expect(WSCG_CANONICAL_MODEL.shaft.damping_n_m_s_per_rad).toBe(2.865);
    expect(Object.keys(WSCG_CANONICAL_MODEL.limits).sort()).toEqual(["left_elbow", "torso"]);
    for (const id of WSCG_ACTUATOR_IDS) expect(WSCG_CANONICAL_MODEL.actuators[id].coordinate).not.toMatch(/^shaft/);

    const nine = structuredClone(WSCG_CANONICAL_MODEL);
    delete (nine.actuators as Record<string, unknown>).right_wrist;
    expect(() => validateCanonicalModel(nine)).toThrow(WscgContractError);
    const actuatedShaft = structuredClone(WSCG_CANONICAL_MODEL);
    actuatedShaft.actuators.hip.coordinate = "shaft_h1";
    expect(() => validateCanonicalModel(actuatedShaft)).toThrow(WscgContractError);
  });

  it("reproduces the Base Case workbook joint torques at t = 0 from the XML torque laws", () => {
    const state = assembleInitialState(WSCG_CANONICAL_MODEL);
    const tau = actuatorTorques(WSCG_CANONICAL_MODEL, { mode: "BASE" }, 0, state.q, state.v);
    expect(tau.left_wrist).toBeCloseTo(16.8, 9);
    expect(tau.left_elbow).toBeCloseTo(16.8, 9);
    expect(tau.left_shoulder).toBeCloseTo(35.0, 9);
    expect(tau.right_shoulder).toBeCloseTo(-63.0, 9);
    expect(tau.right_wrist).toBeCloseTo(0, 9);
    expect(tau.hip).toBeCloseTo(1.4 * (245 + 0.25 * 200 * DEG), 9);
    expect(tau.torso).toBeCloseTo(1.4 * (195 + 0.5 * 50 * DEG + 20 * 65 * DEG), 9);
  });

  it("BASE actuates all 10 torques; ZTCF zeroes all 10 after the kill while shaft flex and gravity remain", () => {
    const state = assembleInitialState(WSCG_CANONICAL_MODEL);
    const q = [...state.q];
    const v = [...state.v];
    const coordinates = WSCG_CANONICAL_MODEL.coordinates;
    q[coordinates.indexOf("left_scapula")] = 0.1;
    v[coordinates.indexOf("right_scapula")] = 0.2;
    v[coordinates.indexOf("right_wrist")] = 0.3;
    const base = actuatorTorques(WSCG_CANONICAL_MODEL, { mode: "BASE" }, 0.1, q, v);
    for (const id of WSCG_ACTUATOR_IDS) expect(Math.abs(base[id])).toBeGreaterThan(0);

    const before = actuatorTorques(WSCG_CANONICAL_MODEL, { mode: "ZTCF", kill_time_s: 0.1 }, 0.0999, q, v);
    expect(before).toEqual(actuatorTorques(WSCG_CANONICAL_MODEL, { mode: "BASE" }, 0.0999, q, v));
    const killed = actuatorTorques(WSCG_CANONICAL_MODEL, { mode: "ZTCF", kill_time_s: 0.1 }, 0.1, q, v);
    for (const id of WSCG_ACTUATOR_IDS) expect(killed[id]).toBe(0);

    const springs = springAndLimitTorques(WSCG_CANONICAL_MODEL, q, v);
    expect(springs[coordinates.indexOf("shaft_h1")]).toBeCloseTo(1500 * DEG, 9);
    const ztcf = simulateCanonicalSwing(WSCG_CANONICAL_MODEL, { mode: "ZTCF", kill_time_s: 0 }, { t_end_s: 0.05, dt_s: 1e-4, sample_times_s: [0, 0.05] });
    const drop = ztcf.samples[1].points.clubhead[2] - ztcf.samples[0].points.clubhead[2];
    expect(Number.isFinite(drop)).toBe(true);
    expect(ztcf.samples[1].shaft_bend_rad).not.toBeCloseTo(ztcf.samples[0].shaft_bend_rad, 6);
  });

  it("assembles the closed right-arm loop from the joint tree and reproduces Base Case t = 0", () => {
    const state = assembleInitialState(WSCG_CANONICAL_MODEL);
    expect(closureResidual(WSCG_CANONICAL_MODEL, state.q)).toBeLessThan(1e-10);
    const coordinates = WSCG_CANONICAL_MODEL.coordinates;
    expect(state.q[coordinates.indexOf("right_shoulder")] / DEG).toBeCloseTo(144.04, 1);
    expect(state.q[coordinates.indexOf("right_elbow")] / DEG).toBeCloseTo(-92.65, 1);
    const pts = worldPoints(WSCG_CANONICAL_MODEL, state.q);
    const ref = BASE_CASE[0];
    expect(inPlaneGap(pts.left_shoulder, ref.ls)).toBeLessThan(1e-4);
    expect(inPlaneGap(pts.left_elbow, ref.le)).toBeLessThan(1e-4);
    expect(inPlaneGap(pts.right_shoulder, ref.rs)).toBeLessThan(1e-4);
    expect(inPlaneGap(pts.right_elbow, ref.re)).toBeLessThan(1e-4);
    expect(inPlaneGap(pts.hands_midpoint, ref.mp)).toBeLessThan(1e-4);
    expect(inPlaneGap(pts.clubhead, ref.ch)).toBeLessThan(1e-4);
  });

  it("BASE forward simulation of the joint tree tracks the submitted model's Base Case output", () => {
    const run = simulateCanonicalSwing(WSCG_CANONICAL_MODEL, { mode: "BASE" }, {
      t_end_s: 0.28, dt_s: 1e-4, sample_times_s: BASE_CASE.map((row) => row.t),
    });
    run.samples.forEach((sample, index) => {
      expect(sample.closure_error_m).toBeLessThan(1e-9);
      expect(inPlaneGap(sample.points.hands_midpoint, BASE_CASE[index].mp)).toBeLessThan(0.003);
      expect(inPlaneGap(sample.points.clubhead, BASE_CASE[index].ch)).toBeLessThan(0.008);
    });
  });
});
