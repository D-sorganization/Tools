import { createHash } from "node:crypto";
import {
  WscgContractError,
  canonicalJson,
  computeHandMidpointTrace,
  computeNetWrench,
  getReferenceFrameArrays,
  validateWscgFixtureAndManifest,
  type Vec3,
  type WscgExplorerFixture,
  type WscgManifest,
} from "./contracts";
import { WSCG_CANONICAL_MODEL, WSCG_IN_M, validateCanonicalModel, type WscgCanonicalModel } from "./a2_canonical_model";
import { simulateCanonicalSwing, type WscgSimulationSample } from "./a2_dynamics";
import { computeA2GripReachChecks, gripReachSpecFromModel, type A2GripReachReport } from "./a2_grip_reach";
import {
  A2_CAMERA_PRESETS,
  A2_SIGNOFF_KEYFRAME_INDICES,
  DEFAULT_A2_CONSTRUCTION_RULE,
  assertContract,
  validateA2ConstructionRule,
  type A2CameraPreset,
  type A2FramePose,
  type A2GolferConstructionRule,
  type A2KeyframeSnapshot,
  type A2OverlayEvaluation,
  type A2ProjectedKeyframe,
  type A2ValidationReport,
  type A2VisualSignoffManifest,
  type A2VisualSignoffRecord,
} from "./a2_contracts";

export * from "./a2_contracts";
export * from "./a2_grip_reach";

const SVG_SCALE = 90;
const SVG_CENTER_X = 180;
const SVG_CENTER_Y_OVERHEAD = 60;
const SVG_CENTER_Y_ELEVATION = 190;
/** Segment lengths that forward kinematics must conserve exactly (XML, inches). */
const SEGMENTS_IN: Array<[keyof A2ProjectedKeyframe, keyof A2ProjectedKeyframe, number]> = [
  ["left_shoulder", "left_elbow", 12], ["left_elbow", "left_wrist", 14],
  ["right_shoulder", "right_elbow", 12], ["right_elbow", "right_wrist", 14],
];
const KEYFRAME_LABELS: Record<number, string> = {
  0: "Model t = 0 (assembled start)",
  35: "25% of the BASE window",
  70: "50% of the BASE window",
  121: "~86% of the BASE window",
  140: "End of the BASE window",
};

interface SvgSegmentStyle { stroke: string; width: number; segment: string; }

function sha256Hex(text: string): string { return createHash("sha256").update(text, "utf8").digest("hex"); }
function distance(a: Vec3, b: Vec3): number { return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]); }

const simulationCache = new WeakMap<WscgCanonicalModel, Map<string, WscgSimulationSample[]>>();

function simulateForRule(model: WscgCanonicalModel, rule: A2GolferConstructionRule, ruleSha: string, frameCount: number): WscgSimulationSample[] {
  const perModel = simulationCache.get(model) ?? new Map<string, WscgSimulationSample[]>();
  simulationCache.set(model, perModel);
  const cached = perModel.get(ruleSha);
  if (cached) return cached;
  const times = Array.from({ length: frameCount }, (_, k) => (k === frameCount - 1 ? rule.t_end_s : (k * rule.t_end_s) / (frameCount - 1)));
  const samples = simulateCanonicalSwing(model, rule.control, { t_end_s: rule.t_end_s, dt_s: rule.dt_s, sample_times_s: times }).samples;
  perModel.set(ruleSha, samples);
  return samples;
}

function toFramePose(model: WscgCanonicalModel, sample: WscgSimulationSample, index: number, fixture: WscgExplorerFixture, rule: A2GolferConstructionRule): A2FramePose {
  const archived = fixture.frames[index];
  const archiveMid: Vec3 = [0, 1, 2].map((k) => (archived.left_hand[k] + archived.right_hand[k]) / 2) as Vec3;
  return {
    frame_index: index, time_s: sample.t_s, mode: rule.control.mode, points: sample.points,
    joint_angles_rad: Object.fromEntries(model.coordinates.map((id, k) => [id, sample.q[k]])),
    closure_error_m: sample.closure_error_m,
    archive_hand_midpoint_gap_m: distance(sample.points.hands_midpoint, archiveMid),
  };
}

function buildValidationReport(poses: A2FramePose[], rule: A2GolferConstructionRule): A2ValidationReport {
  let closureOk = 0;
  let maxClosure = 0;
  let maxSegment = 0;
  let maxGap = 0;
  for (const pose of poses) {
    maxClosure = Math.max(maxClosure, pose.closure_error_m);
    if (pose.closure_error_m <= rule.closure_tol_m) closureOk += 1;
    for (const [a, b, inches] of SEGMENTS_IN) {
      maxSegment = Math.max(maxSegment, Math.abs(distance(pose.points[a], pose.points[b]) - inches * WSCG_IN_M));
    }
    maxGap = Math.max(maxGap, pose.archive_hand_midpoint_gap_m);
  }
  const ok = closureOk === poses.length;
  return {
    ok, blocked_reason: ok ? null : `A2 blocked: right-arm loop closure exceeded ${rule.closure_tol_m} m on ${poses.length - closureOk} frame(s); A1 reference remains available.`,
    frames_checked: poses.length, closure_ok_count: closureOk, max_closure_error_m: maxClosure,
    max_segment_length_err_m: maxSegment, archive_role: "comparison-only", archive_hand_midpoint_max_gap_m: maxGap,
  };
}

function blockedReport(frameCount: number, reason: string): A2ValidationReport {
  return {
    ok: false, blocked_reason: `A2 blocked: ${reason}; A1 reference remains available.`, frames_checked: frameCount,
    closure_ok_count: 0, max_closure_error_m: 0, max_segment_length_err_m: 0, archive_role: "comparison-only", archive_hand_midpoint_max_gap_m: 0,
  };
}

export function projectPointForPreset(point: Vec3, preset: A2CameraPreset): [number, number] {
  if (preset === "face-on") return [point[0], point[2]];
  if (preset === "down-the-line") return [point[1], point[2]];
  return [point[0], point[1]];
}

function buildProjectedKeyframe(pose: A2FramePose, preset: A2CameraPreset): A2ProjectedKeyframe {
  const p = pose.points;
  const keys: Array<keyof A2ProjectedKeyframe> = ["pivot", "spine_top", "left_shoulder", "left_elbow", "left_wrist",
    "right_shoulder", "right_elbow", "right_wrist", "grip_butt", "clubhead"];
  return Object.fromEntries(keys.map((key) => [key, projectPointForPreset(p[key], preset)])) as unknown as A2ProjectedKeyframe;
}

function buildKeyframeSnapshots(poses: A2FramePose[] | null): A2KeyframeSnapshot[] {
  if (!poses) return [];
  return A2_SIGNOFF_KEYFRAME_INDICES.map((frameIndex) => {
    const pose = poses[frameIndex];
    return {
      frame_index: frameIndex, time_s: pose.time_s, label: KEYFRAME_LABELS[frameIndex] ?? `Frame ${frameIndex}`,
      projections: Object.fromEntries(A2_CAMERA_PRESETS.map((preset) => [preset, buildProjectedKeyframe(pose, preset)])) as Record<A2CameraPreset, A2ProjectedKeyframe>,
    };
  });
}

function isVerifiedOwnerSignoff(signoff: A2VisualSignoffRecord, fixtureSha: string, ruleSha: string, report: A2ValidationReport): boolean {
  if (!report.ok || signoff.status !== "approved") return false;
  if (!signoff.reviewer?.trim() || !signoff.reviewed_at?.trim()) return false;
  if (signoff.fixture_sha256 !== fixtureSha || signoff.rule_sha256 !== ruleSha) return false;
  if (!signoff.full_speed_verified) return false;
  const verifiedSet = new Set(signoff.keyframes_verified);
  return A2_SIGNOFF_KEYFRAME_INDICES.every((idx) => verifiedSet.has(idx));
}

function snapshotOverlayBytes(fixture: WscgExplorerFixture): string {
  const refs = getReferenceFrameArrays(fixture);
  const hash = createHash("sha256");
  for (const arr of [refs.ztcf, refs.zvcf, computeHandMidpointTrace(fixture), computeNetWrench(fixture)]) {
    hash.update(new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength));
  }
  return hash.digest("hex");
}

interface SolvedPoses { poses: A2FramePose[] | null; report: A2ValidationReport; gripReach: A2GripReachReport | null; }

function solvePoses(fixture: WscgExplorerFixture, rule: A2GolferConstructionRule, ruleSha: string, model: WscgCanonicalModel): SolvedPoses {
  try {
    validateCanonicalModel(model);
    const samples = simulateForRule(model, rule, ruleSha, fixture.frame_count);
    const poses = samples.map((sample, k) => toFramePose(model, sample, k, fixture, rule));
    const report = buildValidationReport(poses, rule);
    const gripReach = computeA2GripReachChecks(poses, fixture.frames, gripReachSpecFromModel(model));
    if (report.ok && !gripReach.ok) {
      const reason = `A2 blocked: grip/reach check failed (${gripReach.violations[0]}); A1 reference remains available.`;
      return { poses: null, report: { ...report, ok: false, blocked_reason: reason }, gripReach };
    }
    return { poses: report.ok ? poses : null, report, gripReach };
  } catch (error) {
    if (!(error instanceof WscgContractError)) throw error;
    return { poses: null, report: blockedReport(fixture.frame_count, error.message), gripReach: null };
  }
}

/**
 * A2 overlay: poses come only from a forward simulation of the canonical WSCG tree.
 * The fixture contributes nothing but the archived hand midpoint used as a comparison gap.
 */
export function evaluateA2GolferOverlay(
  fixture: WscgExplorerFixture,
  manifest: WscgManifest,
  rule: A2GolferConstructionRule = DEFAULT_A2_CONSTRUCTION_RULE,
  signoffInput?: A2VisualSignoffRecord,
  model: WscgCanonicalModel = WSCG_CANONICAL_MODEL,
): A2OverlayEvaluation {
  validateWscgFixtureAndManifest(fixture, manifest);
  validateA2ConstructionRule(rule);
  const ruleSha = sha256Hex(canonicalJson(rule));
  const beforeBytes = snapshotOverlayBytes(fixture);
  const { poses, report, gripReach } = solvePoses(fixture, rule, ruleSha, model);
  const bitIdentical = beforeBytes === snapshotOverlayBytes(fixture);
  assertContract(bitIdentical, "A2 evaluation mutated Phase 1 scientific overlay buffers");
  const signoff: A2VisualSignoffRecord = signoffInput ?? {
    status: "pending_owner_signoff", reviewer: null, reviewed_at: null,
    fixture_sha256: manifest.payload_sha256, rule_sha256: ruleSha, keyframes_verified: [], full_speed_verified: false,
    notes: "Awaiting Dieter Olson visual sign-off at canonical keyframes and full-speed playback.",
  };
  const signoffManifest: A2VisualSignoffManifest = {
    schema: "wscg_explorer.a2_signoff.v1", fixture_sha256: manifest.payload_sha256, rule_sha256: ruleSha,
    camera_presets: [...A2_CAMERA_PRESETS], keyframe_indices: [...A2_SIGNOFF_KEYFRAME_INDICES],
    validation: report, signoff, default_view_allowed: isVerifiedOwnerSignoff(signoff, manifest.payload_sha256, ruleSha, report),
    bit_identical_overlays_verified: bitIdentical, keyframes: buildKeyframeSnapshots(poses),
  };
  return { available: report.ok, rule, rule_sha256: ruleSha, report, poses, grip_reach: gripReach, signoff_manifest: signoffManifest };
}

export function assertA2DefaultAllowed(evaluation: A2OverlayEvaluation): void {
  assertContract(evaluation.available && evaluation.report.ok, evaluation.report.blocked_reason ?? "A2 is unavailable");
  assertContract(evaluation.signoff_manifest.default_view_allowed,
    "A2 cannot become default without verified owner visual sign-off matching fixture and rule SHA-256 (A1 stays default)");
}

function toSvgCoords(pt: [number, number], preset: A2CameraPreset): [number, number] {
  const cy = preset === "overhead" ? SVG_CENTER_Y_OVERHEAD : SVG_CENTER_Y_ELEVATION;
  return [Number((SVG_CENTER_X + pt[0] * SVG_SCALE).toFixed(2)), Number((cy - pt[1] * SVG_SCALE).toFixed(2))];
}

function svgLine(a: [number, number], b: [number, number], style: SvgSegmentStyle): string {
  return `<line data-segment="${style.segment}" x1="${a[0]}" y1="${a[1]}" x2="${b[0]}" y2="${b[1]}" stroke="${style.stroke}" stroke-width="${style.width}" stroke-linecap="round" />`;
}

export function renderA2SchematicSvg(pose: A2FramePose, preset: A2CameraPreset): string {
  assertContract((A2_CAMERA_PRESETS as readonly string[]).includes(preset), `unsupported camera preset: ${preset}`);
  const proj = buildProjectedKeyframe(pose, preset);
  const at = (key: keyof A2ProjectedKeyframe): [number, number] => toSvgCoords(proj[key], preset);
  const segments: Array<[keyof A2ProjectedKeyframe, keyof A2ProjectedKeyframe, SvgSegmentStyle]> = [
    ["pivot", "spine_top", { stroke: "#64748b", width: 6, segment: "spine" }],
    ["left_shoulder", "right_shoulder", { stroke: "#64748b", width: 5, segment: "shoulders" }],
    ["left_shoulder", "left_elbow", { stroke: "#3b82f6", width: 4, segment: "left-upper-arm" }],
    ["left_elbow", "left_wrist", { stroke: "#60a5fa", width: 3.5, segment: "left-lower-arm" }],
    ["right_shoulder", "right_elbow", { stroke: "#ef4444", width: 4, segment: "right-upper-arm" }],
    ["right_elbow", "right_wrist", { stroke: "#f87171", width: 3.5, segment: "right-lower-arm" }],
    ["grip_butt", "clubhead", { stroke: "#0f172a", width: 2, segment: "club" }],
  ];
  return [
    `<svg data-a2-svg data-camera-preset="${preset}" data-frame-index="${pose.frame_index}" viewBox="0 0 360 280" width="360" height="280" role="img" aria-label="Canonical WSCG model golfer schematic (${preset}, frame ${pose.frame_index})">`,
    ...segments.map(([a, b, style]) => svgLine(at(a), at(b), style)),
    `<circle data-marker="clubhead" cx="${at("clubhead")[0]}" cy="${at("clubhead")[1]}" r="4.5" fill="#0f172a" />`,
    `</svg>`,
  ].join("");
}

export function formatA2MethodsFootnote(rule: A2GolferConstructionRule, ruleSha256: string, report?: A2ValidationReport): string {
  const control = rule.control.mode === "ZTCF" ? `ZTCF (all 10 torques zeroed from t = ${rule.control.kill_time_s} s; shaft flex and gravity kept)` : "BASE (all 10 torques applied)";
  return [
    `A2 rule ${rule.schema} (SHA-256 ${ruleSha256}): pose source ${rule.pose_source}.`,
    `Canonical WSCG joint tree from the submitted XML with 10 torque actuators (hip, torso, left/right scapula, shoulder, elbow, wrist) and 11 flexible shaft hinges, in the 45 deg swing plane under gravity;`,
    `${control}; integrated 0 to ${rule.t_end_s} s at dt = ${rule.dt_s} s with the right-arm loop closed to ${rule.closure_tol_m} m.`,
    `Archived hand, club and force data are ${rule.archive_role} signals${report ? ` (max archive hand-midpoint gap ${report.archive_hand_midpoint_max_gap_m.toFixed(3)} m)` : ""}.`,
    `smoothing=${rule.smoothing}, time_filtering=${rule.time_filtering}, geometry=${rule.geometry_style}.`,
    rule.source_provenance,
  ].join(" ");
}
