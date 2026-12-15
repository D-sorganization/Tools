import { WscgContractError, assertNoForbiddenPurchaseLinks, canonicalJson, type Vec3 } from "./contracts";

export const A2_MANDATORY_CAPTION =
  "Hand positions, club direction and hand forces come from the archive. The torso, shoulders, elbows and arm poses are illustrative. Clubhead position is reconstructed.";

export const A2_GRIP_REGISTRATION_TOL_M = 1e-12;
export const A2_SEGMENT_LENGTH_TOL_M = 1e-12;
export const A2_SIGNOFF_KEYFRAME_INDICES = [0, 35, 70, 121, 140] as const;
export const A2_CAMERA_PRESETS = ["face-on", "down-the-line", "overhead"] as const;
export const A2_FORBIDDEN_ASSET_TOKENS = [
  "driver-head-" + "460cc.xml",
  "capsuled",
  "PyQt" + "6",
  "mujoco_" + "step",
] as const;

export const A2_DEGENERATE_POLE_EPS = 1e-9;

export type A2CameraPreset = (typeof A2_CAMERA_PRESETS)[number];
export type A2ArmSide = "left" | "right";

export interface A2GolferAnchors {
  pelvis: Vec3;
  mid_torso: Vec3;
  neck: Vec3;
  left_shoulder: Vec3;
  right_shoulder: Vec3;
}

export interface A2GolferSegments {
  upper_arm_length_m: number;
  lower_arm_length_m: number;
  upper_torso_length_m: number;
  lower_torso_length_m: number;
  shoulder_half_width_m: number;
}

export interface A2GolferConstructionRule {
  schema: "wscg_explorer.a2_rule.v1";
  anchors: A2GolferAnchors;
  segments: A2GolferSegments;
  left_elbow_pole: Vec3;
  right_elbow_pole: Vec3;
  grip_registration_tol_m: number;
  segment_length_tol_m: number;
  smoothing: "none";
  time_filtering: "none";
  geometry_style: "neutral-schematic";
  source_provenance: string;
}

export interface A2ArmPose {
  shoulder: Vec3;
  elbow: Vec3;
  hand_endpoint: Vec3;
  reach_m: number;
  min_reach_m: number;
  max_reach_m: number;
  reach_ratio: number;
  reach_margin_m: number;
  grip_error_m: number;
  upper_length_err_m: number;
  lower_length_err_m: number;
}

export interface A2FramePose {
  frame_index: number;
  time_s: number;
  pelvis: Vec3;
  mid_torso: Vec3;
  neck: Vec3;
  left_arm: A2ArmPose;
  right_arm: A2ArmPose;
  hand_midpoint: Vec3;
  club_axis_hint: Vec3;
}

export interface A2ReachFailure {
  frame_index: number;
  side: A2ArmSide;
  distance_m: number;
  min_reach_m: number;
  max_reach_m: number;
  reason: string;
}

export interface A2GripFailure {
  frame_index: number;
  side: A2ArmSide;
  grip_error_m: number;
  tolerance_m: number;
}

export interface A2ValidationReport {
  ok: boolean;
  blocked_reason: string | null;
  frames_checked: number;
  grip_registered_count: number;
  reach_passed_count: number;
  max_grip_error_m: number;
  max_left_reach_ratio: number;
  max_right_reach_ratio: number;
  min_reach_margin_m: number;
  max_segment_length_err_m: number;
  reach_failures: A2ReachFailure[];
  grip_failures: A2GripFailure[];
}

export interface A2VisualSignoffRecord {
  status: "pending_owner_signoff" | "approved";
  reviewer: string | null;
  reviewed_at: string | null;
  fixture_sha256: string;
  rule_sha256: string;
  keyframes_verified: number[];
  full_speed_verified: boolean;
  notes: string;
}

export interface A2ProjectedKeyframe {
  pelvis: [number, number];
  neck: [number, number];
  left_shoulder: [number, number];
  left_elbow: [number, number];
  left_hand: [number, number];
  right_shoulder: [number, number];
  right_elbow: [number, number];
  right_hand: [number, number];
}

export interface A2KeyframeSnapshot {
  frame_index: number;
  time_s: number;
  label: string;
  projections: Record<A2CameraPreset, A2ProjectedKeyframe>;
}

export interface A2VisualSignoffManifest {
  schema: "wscg_explorer.a2_signoff.v1";
  fixture_sha256: string;
  rule_sha256: string;
  camera_presets: A2CameraPreset[];
  keyframe_indices: number[];
  validation: A2ValidationReport;
  signoff: A2VisualSignoffRecord;
  default_view_allowed: boolean;
  bit_identical_overlays_verified: boolean;
  keyframes: A2KeyframeSnapshot[];
}

export interface A2OverlayEvaluation {
  available: boolean;
  rule: A2GolferConstructionRule;
  rule_sha256: string;
  report: A2ValidationReport;
  poses: A2FramePose[] | null;
  signoff_manifest: A2VisualSignoffManifest;
}

/**
 * Deterministic A2 construction rule derived from WSCG ModelInputs anthropometric
 * lengths (upper arm 12 in = 0.3048 m, lower arm 14 in = 0.3556 m, shoulder half-width
 * 10 in = 0.254 m, upper/lower torso 15 in = 0.381 m each) anchored in the stance frame.
 */
export const DEFAULT_A2_CONSTRUCTION_RULE: A2GolferConstructionRule = {
  schema: "wscg_explorer.a2_rule.v1",
  anchors: {
    pelvis: [0, 0.12, 0.658],
    mid_torso: [0, 0.12, 1.039],
    neck: [0, 0.12, 1.42],
    left_shoulder: [0.254, 0.12, 1.42],
    right_shoulder: [-0.254, 0.12, 1.42],
  },
  segments: {
    upper_arm_length_m: 0.3048,
    lower_arm_length_m: 0.3556,
    upper_torso_length_m: 0.381,
    lower_torso_length_m: 0.381,
    shoulder_half_width_m: 0.254,
  },
  left_elbow_pole: [0.35, 0.25, -0.9],
  right_elbow_pole: [-0.35, 0.25, -0.9],
  grip_registration_tol_m: A2_GRIP_REGISTRATION_TOL_M,
  segment_length_tol_m: A2_SEGMENT_LENGTH_TOL_M,
  smoothing: "none",
  time_filtering: "none",
  geometry_style: "neutral-schematic",
  source_provenance:
    "WSCG ModelInputs anthropometric lengths (12 in upper arm, 14 in forearm, 10 in shoulder half-width, 15 in torso segments); pure per-frame analytical IK with fixed stance anchors.",
};

export function assertContract(condition: boolean, message: string): void {
  if (!condition) throw new WscgContractError(message);
}

export function assertFiniteVec3(vec: Vec3, label: string): void {
  assertContract(Array.isArray(vec) && vec.length === 3, `${label}: expected Vec3`);
  for (let i = 0; i < 3; i += 1) {
    assertContract(typeof vec[i] === "number" && Number.isFinite(vec[i]), `${label}[${i}]: finite required`);
  }
}

export function assertNoForbiddenAssetTokens(text: string): void {
  assertContract(typeof text === "string", "assertNoForbiddenAssetTokens: text must be a string");
  const lower = text.toLowerCase();
  for (const token of A2_FORBIDDEN_ASSET_TOKENS) {
    assertContract(!lower.includes(token.toLowerCase()), `forbidden asset/hold token detected: ${token}`);
  }
}

export function validateA2ConstructionRule(rule: A2GolferConstructionRule): void {
  assertContract(!!rule && typeof rule === "object", "a2 rule: expected object");
  assertContract(rule.schema === "wscg_explorer.a2_rule.v1", "a2 rule: unsupported schema");
  assertContract(rule.smoothing === "none", "a2 rule: smoothing must be 'none' (pure per-frame rule)");
  assertContract(rule.time_filtering === "none", "a2 rule: time_filtering must be 'none'");
  assertContract(rule.geometry_style === "neutral-schematic", "a2 rule: neutral-schematic geometry required");
  assertFiniteVec3(rule.anchors.pelvis, "anchors.pelvis");
  assertFiniteVec3(rule.anchors.mid_torso, "anchors.mid_torso");
  assertFiniteVec3(rule.anchors.neck, "anchors.neck");
  assertFiniteVec3(rule.anchors.left_shoulder, "anchors.left_shoulder");
  assertFiniteVec3(rule.anchors.right_shoulder, "anchors.right_shoulder");
  assertFiniteVec3(rule.left_elbow_pole, "left_elbow_pole");
  assertFiniteVec3(rule.right_elbow_pole, "right_elbow_pole");
  assertContract(Math.hypot(...rule.left_elbow_pole) > A2_DEGENERATE_POLE_EPS, "left_elbow_pole: non-zero required");
  assertContract(Math.hypot(...rule.right_elbow_pole) > A2_DEGENERATE_POLE_EPS, "right_elbow_pole: non-zero required");
  for (const [key, val] of Object.entries(rule.segments)) {
    assertContract(typeof val === "number" && Number.isFinite(val) && val > 0, `segments.${key}: > 0 required`);
  }
  assertContract(rule.grip_registration_tol_m > 0 && Number.isFinite(rule.grip_registration_tol_m), "grip_registration_tol_m: > 0 required");
  assertContract(rule.segment_length_tol_m > 0 && Number.isFinite(rule.segment_length_tol_m), "segment_length_tol_m: > 0 required");
  const serialized = canonicalJson(rule);
  assertNoForbiddenPurchaseLinks(serialized);
  assertNoForbiddenAssetTokens(serialized);
}
