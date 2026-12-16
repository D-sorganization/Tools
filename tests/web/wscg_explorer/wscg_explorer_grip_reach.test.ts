import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { WscgContractError, type Vec3, type WscgExplorerFixture, type WscgManifest } from "../../../src/web/wscg_explorer/contracts";
import { WSCG_CANONICAL_MODEL, WSCG_IN_M } from "../../../src/web/wscg_explorer/a2_canonical_model";
import { evaluateA2GolferOverlay, type A2FramePose } from "../../../src/web/wscg_explorer/a2_golfer";
import { computeA2GripReachChecks, gripReachSpecFromModel } from "../../../src/web/wscg_explorer/a2_grip_reach";
import { renderWscgExplorerMarkup } from "../../../src/web/wscg_explorer/WscgExplorerView";

function loadReferenceFixture(): { manifest: WscgManifest; fixture: WscgExplorerFixture } {
  const fixturePath = resolve("tests/fixtures/wscg_explorer/a1_141_reference.v1.json");
  return JSON.parse(readFileSync(fixturePath, "utf8")) as { manifest: WscgManifest; fixture: WscgExplorerFixture };
}

const shift = (p: Vec3, d: Vec3): Vec3 => [p[0] + d[0], p[1] + d[1], p[2] + d[2]];

describe("Tools#6390 Phase 2 grip/reach checks (A2 canonical-model golfer)", () => {
  const raw = loadReferenceFixture();
  const evaluation = evaluateA2GolferOverlay(raw.fixture, raw.manifest);
  const poses = evaluation.poses as A2FramePose[];

  it("derives the grip and reach spec from the canonical joint tree (XML lengths, not archive)", () => {
    const spec = gripReachSpecFromModel(WSCG_CANONICAL_MODEL);
    expect(spec.grip_separation_m).toBeCloseTo(3 * WSCG_IN_M, 15);
    expect(spec.upper_arm_m).toEqual({ left: 12 * WSCG_IN_M, right: 12 * WSCG_IN_M });
    expect(spec.forearm_m).toEqual({ left: 14 * WSCG_IN_M, right: 14 * WSCG_IN_M });
    expect(spec.tol_m).toBeGreaterThan(0);
  });

  it("holds both hands on the grip and keeps both arms within reach on all 141 frames", () => {
    const report = evaluation.grip_reach;
    expect(report).not.toBeNull();
    expect(report!.ok).toBe(true);
    expect(report!.violations).toEqual([]);
    expect(report!.frames_checked).toBe(141);
    expect(report!.max_grip_separation_err_m).toBeLessThan(1e-9);
    for (const side of ["left", "right"] as const) {
      expect(report!.max_reach_ratio[side]).toBeLessThanOrEqual(1 + 1e-9);
      expect(report!.max_reach_ratio[side]).toBeGreaterThan(0.5);
      expect(Number.isFinite(report!.archive_grip_max_gap_m[side])).toBe(true);
    }
    expect(report!.archive_role).toBe("comparison-only");
  });

  it("flags a hand that leaves the grip and an arm stretched past its reach", () => {
    const spec = gripReachSpecFromModel(WSCG_CANONICAL_MODEL);
    const offGrip = structuredClone(poses);
    offGrip[10].points.right_wrist = shift(offGrip[10].points.right_wrist, [0.02, 0, 0]);
    const gripReport = computeA2GripReachChecks(offGrip, raw.fixture.frames, spec);
    expect(gripReport.ok).toBe(false);
    expect(gripReport.violations.some((v) => /grip/.test(v) && /frame 10/.test(v))).toBe(true);

    const overReach = structuredClone(poses);
    const p = overReach[20].points;
    const away: Vec3 = [p.left_wrist[0] - p.left_shoulder[0], p.left_wrist[1] - p.left_shoulder[1], p.left_wrist[2] - p.left_shoulder[2]];
    const len = Math.hypot(...away);
    const reach = spec.upper_arm_m.left + spec.forearm_m.left + 0.05;
    p.left_wrist = shift(p.left_shoulder, away.map((c) => (c / len) * reach) as Vec3);
    const reachReport = computeA2GripReachChecks(overReach, raw.fixture.frames, spec);
    expect(reachReport.ok).toBe(false);
    expect(reachReport.max_reach_ratio.left).toBeGreaterThan(1);
    expect(reachReport.violations.some((v) => /reach/.test(v) && /left/.test(v) && /frame 20/.test(v))).toBe(true);
  });

  it("keeps archive hands comparison-only: moving them changes gaps, never the verdict", () => {
    const spec = gripReachSpecFromModel(WSCG_CANONICAL_MODEL);
    const moved = structuredClone(raw.fixture.frames);
    moved.forEach((frame) => { frame.left_hand = shift(frame.left_hand, [0.5, 0.5, 0.5]); });
    const base = computeA2GripReachChecks(poses, raw.fixture.frames, spec);
    const shifted = computeA2GripReachChecks(poses, moved, spec);
    expect(shifted.ok).toBe(base.ok);
    expect(shifted.max_grip_separation_err_m).toBe(base.max_grip_separation_err_m);
    expect(shifted.archive_grip_max_gap_m.left).not.toBe(base.archive_grip_max_gap_m.left);
    expect(shifted.archive_grip_max_gap_m.right).toBe(base.archive_grip_max_gap_m.right);
  });

  it("enforces DbC preconditions", () => {
    const spec = gripReachSpecFromModel(WSCG_CANONICAL_MODEL);
    expect(() => computeA2GripReachChecks([], raw.fixture.frames, spec)).toThrow(WscgContractError);
    expect(() => computeA2GripReachChecks(poses, raw.fixture.frames.slice(0, 5), spec)).toThrow(WscgContractError);
    expect(() => computeA2GripReachChecks(poses, raw.fixture.frames, { ...spec, tol_m: 0 })).toThrow(WscgContractError);
  });

  it("renders the grip/reach check line in the A2 panel", () => {
    const html = renderWscgExplorerMarkup(raw.fixture, raw.manifest, { showIllustrativeGolfer: true, frameIndex: 70 });
    expect(html).toContain('data-a2-grip-reach="ok"');
    expect(html).toMatch(/Both hands on grip: 141\/141/);
    expect(html).toMatch(/Reach \(lead\/trail\): \d+(\.\d+)?% \/ \d+(\.\d+)?%/);
  });

  it("keeps the A2 schematic and SHA footer inside a 390 px phone viewport", () => {
    const html = renderWscgExplorerMarkup(raw.fixture, raw.manifest, { showIllustrativeGolfer: true, frameIndex: 70 });
    expect(html).toContain(".wscg-explorer svg{max-width:100%;height:auto}");
    expect(html).toContain(".wscg-explorer code{overflow-wrap:anywhere}");
    expect(html).toMatch(/.wscg-a2-footnote{[^}]*overflow-wrap:anywhere/);
  });
});
