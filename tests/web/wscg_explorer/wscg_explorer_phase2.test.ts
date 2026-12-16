import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  WscgContractError,
  assertNoForbiddenPurchaseLinks,
  canonicalJson,
  computeHandMidpointTrace,
  computeNetWrench,
  getReferenceFrameArrays,
  type WscgExplorerFixture,
  type WscgManifest,
} from "../../../src/web/wscg_explorer/contracts";
import { WSCG_CANONICAL_MODEL } from "../../../src/web/wscg_explorer/a2_canonical_model";
import {
  A2_CAMERA_PRESETS,
  A2_FORBIDDEN_ASSET_TOKENS,
  A2_MANDATORY_CAPTION,
  A2_SIGNOFF_KEYFRAME_INDICES,
  DEFAULT_A2_CONSTRUCTION_RULE,
  assertA2DefaultAllowed,
  evaluateA2GolferOverlay,
  renderA2SchematicSvg,
  validateA2ConstructionRule,
  type A2VisualSignoffRecord,
} from "../../../src/web/wscg_explorer/a2_golfer";
import { renderWscgExplorerMarkup } from "../../../src/web/wscg_explorer/WscgExplorerView";

function sha256Hex(text: string): string {
  return createHash("sha256").update(text, "utf8").digest("hex");
}

function loadReferenceFixture(): { manifest: WscgManifest; fixture: WscgExplorerFixture } {
  const fixturePath = resolve("tests/fixtures/wscg_explorer/a1_141_reference.v1.json");
  return JSON.parse(readFileSync(fixturePath, "utf8")) as { manifest: WscgManifest; fixture: WscgExplorerFixture };
}

function withManifest(fixture: WscgExplorerFixture, manifest: WscgManifest): WscgManifest {
  return { ...manifest, payload_sha256: sha256Hex(canonicalJson(fixture)) };
}

describe("Tools#6390 WSCG Explorer Phase 2 (A2 golfer driven by the canonical WSCG joint tree)", () => {
  const raw = loadReferenceFixture();

  it("derives all 141 A2 poses from the canonical joint tree with the right-arm loop closed", () => {
    const evaluation = evaluateA2GolferOverlay(raw.fixture, raw.manifest);
    expect(evaluation.available).toBe(true);
    expect(evaluation.report.ok).toBe(true);
    expect(evaluation.report.frames_checked).toBe(141);
    expect(evaluation.report.closure_ok_count).toBe(141);
    expect(evaluation.report.max_closure_error_m).toBeLessThanOrEqual(DEFAULT_A2_CONSTRUCTION_RULE.closure_tol_m);
    expect(evaluation.report.max_segment_length_err_m).toBeLessThan(1e-9);
    expect(evaluation.report.archive_role).toBe("comparison-only");
    expect(evaluation.poses).toHaveLength(141);
    expect(evaluation.poses?.[0].time_s).toBe(0);
    expect(evaluation.poses?.[140].time_s).toBeCloseTo(DEFAULT_A2_CONSTRUCTION_RULE.t_end_s, 12);
    expect(evaluation.poses?.[0].mode).toBe("BASE");
    const repeated = evaluateA2GolferOverlay(raw.fixture, raw.manifest);
    expect(canonicalJson(repeated.poses)).toBe(canonicalJson(evaluation.poses));
  });

  it("never derives torso or arm poses from archived data (archive is a comparison signal only)", () => {
    const moved = structuredClone(raw.fixture);
    moved.frames.forEach((frame) => {
      frame.left_hand = [frame.left_hand[0] + 0.9, frame.left_hand[1] - 0.4, frame.left_hand[2] + 0.3];
      frame.right_hand = [frame.right_hand[0] - 0.7, frame.right_hand[1], frame.right_hand[2] - 0.2];
    });
    const base = evaluateA2GolferOverlay(raw.fixture, raw.manifest);
    const shifted = evaluateA2GolferOverlay(moved, withManifest(moved, raw.manifest));
    expect(shifted.available).toBe(true);
    expect(canonicalJson(shifted.poses?.map((pose) => pose.points))).toBe(canonicalJson(base.poses?.map((pose) => pose.points)));
    expect(canonicalJson(shifted.poses?.map((pose) => pose.joint_angles_rad))).toBe(canonicalJson(base.poses?.map((pose) => pose.joint_angles_rad)));
    expect(shifted.report.archive_hand_midpoint_max_gap_m).not.toBe(base.report.archive_hand_midpoint_max_gap_m);
  });

  it("keeps scientific overlay Float64Array buffers bit-identical with A2 off vs on", () => {
    const beforeRefs = getReferenceFrameArrays(raw.fixture);
    const beforeTrace = computeHandMidpointTrace(raw.fixture);
    const beforeWrench = computeNetWrench(raw.fixture);
    const a1Html = renderWscgExplorerMarkup(raw.fixture, raw.manifest);
    const a2Html = renderWscgExplorerMarkup(raw.fixture, raw.manifest, { showIllustrativeGolfer: true, frameIndex: 70, cameraPreset: "face-on" });
    const afterRefs = getReferenceFrameArrays(raw.fixture);
    expect(new Uint8Array(afterRefs.ztcf.buffer)).toEqual(new Uint8Array(beforeRefs.ztcf.buffer));
    expect(new Uint8Array(afterRefs.zvcf.buffer)).toEqual(new Uint8Array(beforeRefs.zvcf.buffer));
    expect(new Uint8Array(computeHandMidpointTrace(raw.fixture).buffer)).toEqual(new Uint8Array(beforeTrace.buffer));
    expect(new Uint8Array(computeNetWrench(raw.fixture).buffer)).toEqual(new Uint8Array(beforeWrench.buffer));
    expect(a1Html).toContain('data-active-view="A1"');
    expect(a2Html).toContain('data-active-view="A2"');
  });

  it("blocks A2 only (A1 preserved) when the canonical tree cannot assemble", () => {
    const broken = structuredClone(WSCG_CANONICAL_MODEL);
    broken.initial.left_shoulder.position_rad = Math.PI / 2;
    const blocked = evaluateA2GolferOverlay(raw.fixture, raw.manifest, DEFAULT_A2_CONSTRUCTION_RULE, undefined, broken);
    expect(blocked.available).toBe(false);
    expect(blocked.poses).toBeNull();
    expect(blocked.report.blocked_reason).toMatch(/assembly/);
    const html = renderWscgExplorerMarkup(raw.fixture, raw.manifest, { showIllustrativeGolfer: true, a2Model: broken });
    expect(html).toContain('data-active-view="A1"');
    expect(html).toContain('data-a2-status="blocked"');
    expect(html).toContain('data-section="hand-midpoint-trace"');
    expect(html).toContain('data-section="provenance-footer"');
  });

  it("enforces DbC guards on the A2 rule (canonical pose source, comparison-only archive, no smoothing)", () => {
    expect(() => validateA2ConstructionRule(DEFAULT_A2_CONSTRUCTION_RULE)).not.toThrow();
    const archivePoses = { ...structuredClone(DEFAULT_A2_CONSTRUCTION_RULE), pose_source: "archive-hand-ik" as unknown as "canonical-joint-tree-forward-simulation" };
    expect(() => validateA2ConstructionRule(archivePoses)).toThrow(WscgContractError);
    const archiveInput = { ...structuredClone(DEFAULT_A2_CONSTRUCTION_RULE), archive_role: "pose-input" as unknown as "comparison-only" };
    expect(() => validateA2ConstructionRule(archiveInput)).toThrow(WscgContractError);
    const smoothed = { ...structuredClone(DEFAULT_A2_CONSTRUCTION_RULE), smoothing: "kalman" as unknown as "none" };
    expect(() => validateA2ConstructionRule(smoothed)).toThrow(WscgContractError);
    const badStep = { ...structuredClone(DEFAULT_A2_CONSTRUCTION_RULE), dt_s: 0 };
    expect(() => validateA2ConstructionRule(badStep)).toThrow(WscgContractError);
    const heldAsset = { ...structuredClone(DEFAULT_A2_CONSTRUCTION_RULE), source_provenance: "uses driver-head-460cc.xml mesh" };
    expect(() => validateA2ConstructionRule(heldAsset)).toThrow(WscgContractError);
  });

  it("gates A2 default promotion behind explicit verified owner visual sign-off and keyframe packet", () => {
    const pendingEval = evaluateA2GolferOverlay(raw.fixture, raw.manifest);
    expect(pendingEval.signoff_manifest.signoff.status).toBe("pending_owner_signoff");
    expect(pendingEval.signoff_manifest.default_view_allowed).toBe(false);
    expect(pendingEval.signoff_manifest.keyframe_indices).toEqual([...A2_SIGNOFF_KEYFRAME_INDICES]);
    expect(pendingEval.signoff_manifest.camera_presets).toEqual([...A2_CAMERA_PRESETS]);
    expect(pendingEval.signoff_manifest.keyframes).toHaveLength(A2_SIGNOFF_KEYFRAME_INDICES.length);
    expect(pendingEval.signoff_manifest.bit_identical_overlays_verified).toBe(true);
    expect(() => assertA2DefaultAllowed(pendingEval)).toThrow(WscgContractError);
    expect(() => renderWscgExplorerMarkup(raw.fixture, raw.manifest, { requestA2AsDefault: true })).toThrow(WscgContractError);

    const mismatchedSignoff: A2VisualSignoffRecord = {
      status: "approved", reviewer: "Dieter Olson", reviewed_at: "2026-12-15T20:00:00Z",
      fixture_sha256: "0".repeat(64), rule_sha256: pendingEval.rule_sha256,
      keyframes_verified: [...A2_SIGNOFF_KEYFRAME_INDICES], full_speed_verified: true,
      notes: "Stale fixture sign-off must fail.",
    };
    const mismatchedEval = evaluateA2GolferOverlay(raw.fixture, raw.manifest, DEFAULT_A2_CONSTRUCTION_RULE, mismatchedSignoff);
    expect(mismatchedEval.signoff_manifest.default_view_allowed).toBe(false);
    expect(() => assertA2DefaultAllowed(mismatchedEval)).toThrow(WscgContractError);

    const validSignoff: A2VisualSignoffRecord = { ...mismatchedSignoff, fixture_sha256: raw.manifest.payload_sha256, notes: "Owner approved keyframes and full-speed playback." };
    const approvedEval = evaluateA2GolferOverlay(raw.fixture, raw.manifest, DEFAULT_A2_CONSTRUCTION_RULE, validSignoff);
    expect(approvedEval.signoff_manifest.default_view_allowed).toBe(true);
    expect(() => assertA2DefaultAllowed(approvedEval)).not.toThrow();
    const approvedHtml = renderWscgExplorerMarkup(raw.fixture, raw.manifest, { requestA2AsDefault: true, a2Signoff: validSignoff });
    expect(approvedHtml).toContain('data-active-view="A2"');
    expect(approvedHtml).toContain("data-view-a1");
    expect(approvedHtml).toContain('data-a2-signoff-status="approved"');
  });

  it("renders the mandatory caption, methods footnote, 3 camera presets and zero forbidden tokens", () => {
    const evaluation = evaluateA2GolferOverlay(raw.fixture, raw.manifest);
    const pose70 = evaluation.poses?.[70];
    expect(pose70).toBeDefined();
    for (const preset of A2_CAMERA_PRESETS) {
      const svg = renderA2SchematicSvg(pose70!, preset);
      expect(svg).toContain(`data-camera-preset="${preset}"`);
      for (const segment of ["spine", "left-upper-arm", "right-lower-arm", "club"]) expect(svg).toContain(`data-segment="${segment}"`);
    }
    const html = renderWscgExplorerMarkup(raw.fixture, raw.manifest, { showIllustrativeGolfer: true, frameIndex: 121, cameraPreset: "down-the-line" });
    expect(html).toContain("data-a2-toggle");
    expect(html).toContain('data-a2-status="active"');
    expect(html).toContain(A2_MANDATORY_CAPTION);
    expect(html).toContain('data-section="a2-methods-footnote"');
    expect(html).toContain("10 torque actuators");
    expect(html).toContain("141/141");
    expect(html).toContain('data-a2-signoff-status="pending_owner_signoff"');
    expect(html).not.toMatch(/two-bone|stance-frame shoulder anchors/i);
    const lower = html.toLowerCase();
    expect(() => assertNoForbiddenPurchaseLinks(lower)).not.toThrow();
    for (const token of A2_FORBIDDEN_ASSET_TOKENS) expect(lower).not.toContain(token.toLowerCase());
  });
});
