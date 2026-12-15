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
import {
  A2_CAMERA_PRESETS,
  A2_FORBIDDEN_ASSET_TOKENS,
  A2_GRIP_REGISTRATION_TOL_M,
  A2_MANDATORY_CAPTION,
  A2_SEGMENT_LENGTH_TOL_M,
  A2_SIGNOFF_KEYFRAME_INDICES,
  DEFAULT_A2_CONSTRUCTION_RULE,
  assertA2DefaultAllowed,
  evaluateA2GolferOverlay,
  renderA2SchematicSvg,
  solveA2FramePose,
  solveTwoBoneArmPose,
  validateA2ConstructionRule,
  type A2VisualSignoffRecord,
} from "../../../src/web/wscg_explorer/a2_golfer";
import { renderWscgExplorerMarkup } from "../../../src/web/wscg_explorer/WscgExplorerView";

function sha256Hex(text: string): string {
  return createHash("sha256").update(text, "utf8").digest("hex");
}

function loadReferenceFixture(): { manifest: WscgManifest; fixture: WscgExplorerFixture } {
  const fixturePath = resolve("tests/fixtures/wscg_explorer/a1_141_reference.v1.json");
  return JSON.parse(readFileSync(fixturePath, "utf8")) as {
    manifest: WscgManifest;
    fixture: WscgExplorerFixture;
  };
}

describe("Tools#6390 WSCG ZTCF/ZVCF Explorer Phase 2 (A2 Illustrative Golfer, Grip/Reach & Sign-off)", () => {
  const raw = loadReferenceFixture();

  it("passes 141/141 grip registration and reach checks with pure per-frame deterministic construction", () => {
    const evaluation = evaluateA2GolferOverlay(raw.fixture, raw.manifest);
    expect(evaluation.available).toBe(true);
    expect(evaluation.report.ok).toBe(true);
    expect(evaluation.report.blocked_reason).toBeNull();
    expect(evaluation.report.frames_checked).toBe(141);
    expect(evaluation.report.grip_registered_count).toBe(141);
    expect(evaluation.report.reach_passed_count).toBe(141);
    expect(evaluation.report.max_grip_error_m).toBeLessThanOrEqual(A2_GRIP_REGISTRATION_TOL_M);
    expect(evaluation.report.max_segment_length_err_m).toBeLessThanOrEqual(A2_SEGMENT_LENGTH_TOL_M);
    expect(evaluation.report.max_left_reach_ratio).toBeLessThan(1.0);
    expect(evaluation.report.max_right_reach_ratio).toBeLessThan(1.0);
    expect(evaluation.report.min_reach_margin_m).toBeGreaterThan(0);
    expect(evaluation.poses).toHaveLength(141);

    // Pure function of each archived frame (no smoothing or time filtering)
    const isolated70 = solveA2FramePose(raw.fixture.frames[70], 70, raw.fixture.time_s[70]);
    expect(isolated70).toEqual(evaluation.poses?.[70]);
    const repeated = evaluateA2GolferOverlay(raw.fixture, raw.manifest);
    expect(canonicalJson(repeated.poses)).toBe(canonicalJson(evaluation.poses));
  });

  it("keeps scientific overlay Float64Array buffers bit-identical with A2 off vs on", () => {
    const beforeRefs = getReferenceFrameArrays(raw.fixture);
    const beforeTrace = computeHandMidpointTrace(raw.fixture);
    const beforeWrench = computeNetWrench(raw.fixture);

    const a1Html = renderWscgExplorerMarkup(raw.fixture, raw.manifest);
    const a2Html = renderWscgExplorerMarkup(raw.fixture, raw.manifest, {
      showIllustrativeGolfer: true,
      frameIndex: 70,
      cameraPreset: "face-on",
    });

    const afterRefs = getReferenceFrameArrays(raw.fixture);
    const afterTrace = computeHandMidpointTrace(raw.fixture);
    const afterWrench = computeNetWrench(raw.fixture);

    expect(new Uint8Array(afterRefs.ztcf.buffer)).toEqual(new Uint8Array(beforeRefs.ztcf.buffer));
    expect(new Uint8Array(afterRefs.zvcf.buffer)).toEqual(new Uint8Array(beforeRefs.zvcf.buffer));
    expect(new Uint8Array(afterTrace.buffer)).toEqual(new Uint8Array(beforeTrace.buffer));
    expect(new Uint8Array(afterWrench.buffer)).toEqual(new Uint8Array(beforeWrench.buffer));
    expect(a1Html).toContain('data-active-view="A1"');
    expect(a2Html).toContain('data-active-view="A2"');
  });

  it("fails closed on over-reach or under-reach without clamping, blocking A2 only while preserving A1", () => {
    const overReachFixture = structuredClone(raw.fixture);
    overReachFixture.frames[42].left_hand = [2.5, -0.2, 1.1];
    const overReachManifest: WscgManifest = {
      ...raw.manifest,
      payload_sha256: sha256Hex(canonicalJson(overReachFixture)),
    };

    expect(() =>
      solveTwoBoneArmPose(
        DEFAULT_A2_CONSTRUCTION_RULE.anchors.left_shoulder,
        overReachFixture.frames[42].left_hand,
        DEFAULT_A2_CONSTRUCTION_RULE,
        "left",
      ),
    ).toThrow(WscgContractError);

    const evalBlocked = evaluateA2GolferOverlay(overReachFixture, overReachManifest);
    expect(evalBlocked.available).toBe(false);
    expect(evalBlocked.poses).toBeNull();
    expect(evalBlocked.report.ok).toBe(false);
    expect(evalBlocked.report.reach_failures.length).toBeGreaterThanOrEqual(1);
    expect(evalBlocked.report.reach_failures[0].frame_index).toBe(42);
    expect(evalBlocked.report.reach_failures[0].side).toBe("left");

    // Rendering with A2 requested must NOT crash A1; A2 is blocked while A1 stays available
    const html = renderWscgExplorerMarkup(overReachFixture, overReachManifest, {
      showIllustrativeGolfer: true,
    });
    expect(html).toContain('data-active-view="A1"');
    expect(html).toContain('data-a2-status="blocked"');
    expect(html).toContain('data-section="hand-midpoint-trace"');
    expect(html).toContain('data-section="net-wrench"');
    expect(html).toContain('data-section="provenance-footer"');

    // Under-reach (< |L_lower - L_upper|) must also fail closed
    const shoulder = DEFAULT_A2_CONSTRUCTION_RULE.anchors.right_shoulder;
    expect(() =>
      solveTwoBoneArmPose(
        shoulder,
        [shoulder[0] + 0.01, shoulder[1], shoulder[2]],
        DEFAULT_A2_CONSTRUCTION_RULE,
        "right",
      ),
    ).toThrow(WscgContractError);
  });

  it("enforces DbC guards on A2 construction rule (no smoothing, no invalid lengths or held assets)", () => {
    expect(() => validateA2ConstructionRule(DEFAULT_A2_CONSTRUCTION_RULE)).not.toThrow();

    const badLength = structuredClone(DEFAULT_A2_CONSTRUCTION_RULE);
    badLength.segments.upper_arm_length_m = 0;
    expect(() => validateA2ConstructionRule(badLength)).toThrow(WscgContractError);

    const smoothed = {
      ...structuredClone(DEFAULT_A2_CONSTRUCTION_RULE),
      smoothing: "kalman" as unknown as "none",
    };
    expect(() => validateA2ConstructionRule(smoothed)).toThrow(WscgContractError);

    const heldAsset = structuredClone(DEFAULT_A2_CONSTRUCTION_RULE);
    heldAsset.source_provenance = "uses driver-head-460cc.xml mesh";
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
    expect(() =>
      renderWscgExplorerMarkup(raw.fixture, raw.manifest, { requestA2AsDefault: true }),
    ).toThrow(WscgContractError);

    // Mismatched SHA sign-off must still fail closed
    const mismatchedSignoff: A2VisualSignoffRecord = {
      status: "approved",
      reviewer: "Dieter Olson",
      reviewed_at: "2026-12-15T20:00:00Z",
      fixture_sha256: "0".repeat(64),
      rule_sha256: pendingEval.rule_sha256,
      keyframes_verified: [...A2_SIGNOFF_KEYFRAME_INDICES],
      full_speed_verified: true,
      notes: "Stale fixture sign-off must fail.",
    };
    const mismatchedEval = evaluateA2GolferOverlay(
      raw.fixture,
      raw.manifest,
      DEFAULT_A2_CONSTRUCTION_RULE,
      mismatchedSignoff,
    );
    expect(mismatchedEval.signoff_manifest.default_view_allowed).toBe(false);
    expect(() => assertA2DefaultAllowed(mismatchedEval)).toThrow(WscgContractError);

    // Valid matching owner sign-off permits default promotion while keeping A1 one click away
    const validSignoff: A2VisualSignoffRecord = {
      ...mismatchedSignoff,
      fixture_sha256: raw.manifest.payload_sha256,
      notes: "Owner approved keyframes and full-speed playback.",
    };
    const approvedEval = evaluateA2GolferOverlay(
      raw.fixture,
      raw.manifest,
      DEFAULT_A2_CONSTRUCTION_RULE,
      validSignoff,
    );
    expect(approvedEval.signoff_manifest.default_view_allowed).toBe(true);
    expect(() => assertA2DefaultAllowed(approvedEval)).not.toThrow();

    const approvedHtml = renderWscgExplorerMarkup(raw.fixture, raw.manifest, {
      requestA2AsDefault: true,
      a2Signoff: validSignoff,
    });
    expect(approvedHtml).toContain('data-active-view="A2"');
    expect(approvedHtml).toContain('data-view-a1');
    expect(approvedHtml).toContain('data-a2-signoff-status="approved"');
  });

  it("renders mandatory A2 caption, published methods footnote, 3 camera presets, and zero forbidden tokens", () => {
    const evaluation = evaluateA2GolferOverlay(raw.fixture, raw.manifest);
    const pose70 = evaluation.poses?.[70];
    expect(pose70).toBeDefined();

    for (const preset of A2_CAMERA_PRESETS) {
      const svg = renderA2SchematicSvg(pose70!, preset);
      expect(svg).toContain("<svg");
      expect(svg).toContain(`data-camera-preset="${preset}"`);
      expect(svg).toContain('data-segment="left-upper-arm"');
      expect(svg).toContain('data-segment="right-lower-arm"');
    }

    const html = renderWscgExplorerMarkup(raw.fixture, raw.manifest, {
      showIllustrativeGolfer: true,
      frameIndex: 121,
      cameraPreset: "down-the-line",
    });

    expect(html).toContain('data-a2-toggle');
    expect(html).toContain('data-section="a2-illustrative-golfer"');
    expect(html).toContain('data-a2-status="active"');
    expect(html).toContain(A2_MANDATORY_CAPTION);
    expect(html).toContain('data-section="a2-methods-footnote"');
    expect(html).toContain("0.3048");
    expect(html).toContain("0.3556");
    expect(html).toContain('data-camera-preset="down-the-line"');
    expect(html).toContain('data-a2-signoff-status="pending_owner_signoff"');
    expect(html).toContain("141/141");

    const lower = html.toLowerCase();
    expect(() => assertNoForbiddenPurchaseLinks(lower)).not.toThrow();
    for (const token of A2_FORBIDDEN_ASSET_TOKENS) {
      expect(lower).not.toContain(token.toLowerCase());
    }
  });
});
