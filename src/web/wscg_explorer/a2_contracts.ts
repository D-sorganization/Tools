import { WscgContractError, assertNoForbiddenPurchaseLinks, canonicalJson, type Vec3 } from "./contracts";
import type { WscgControl } from "./a2_dynamics";
import type { WscgWorldPoints } from "./a2_kinematics";
import type { A2GripReachReport } from "./a2_grip_reach";

export const A2_MANDATORY_CAPTION =
  "Torso, scapula, shoulder, elbow and wrist poses come only from the canonical WSCG joint tree (10 torque actuators, flexible shaft, gravity) simulated on its own clock. Archived hand positions, club direction and hand forces are comparison signals only.";

export const A2_SIGNOFF_KEYFRAME_INDICES = [0, 35, 70, 121, 140] as const;
export const A2_CAMERA_PRESETS = ["face-on", "down-the-line", "overhead"] as const;
export const A2_FORBIDDEN_ASSET_TOKENS = [
  "driver-head-" + "460cc.xml",
  "capsuled",
  "PyQt" + "6",
  "mujoco_" + "step",
] as const;

export type A2CameraPreset = (typeof A2_CAMERA_PRESETS)[number];

/** A2 rule v2: poses are a forward simulation of the canonical tree; the archive is never an input. */
export interface A2GolferConstructionRule {
  schema: "wscg_explorer.a2_rule.v2";
  pose_source: "canonical-joint-tree-forward-simulation";
  archive_role: "comparison-only";
  control: WscgControl;
  t_end_s: number;
  dt_s: number;
  closure_tol_m: number;
  smoothing: "none";
  time_filtering: "none";
  geometry_style: "neutral-schematic";
  source_provenance: string;
}

export interface A2FramePose {
  frame_index: number;
  /** Canonical model clock (s), not the archive clock. */
  time_s: number;
  mode: WscgControl["mode"];
  points: WscgWorldPoints;
  joint_angles_rad: Record<string, number>;
  closure_error_m: number;
  /** Comparison only: distance from the model hands midpoint to the archived hands midpoint. */
  archive_hand_midpoint_gap_m: number;
}

export interface A2ValidationReport {
  ok: boolean;
  blocked_reason: string | null;
  frames_checked: number;
  closure_ok_count: number;
  max_closure_error_m: number;
  max_segment_length_err_m: number;
  archive_role: "comparison-only";
  archive_hand_midpoint_max_gap_m: number;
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
  pivot: [number, number];
  spine_top: [number, number];
  left_shoulder: [number, number];
  left_elbow: [number, number];
  left_wrist: [number, number];
  right_shoulder: [number, number];
  right_elbow: [number, number];
  right_wrist: [number, number];
  grip_butt: [number, number];
  clubhead: [number, number];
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
  /** Grip (both hands on the club) and reach (arm length) checks; null when A2 could not be simulated. */
  grip_reach: A2GripReachReport | null;
  signoff_manifest: A2VisualSignoffManifest;
}

/** BASE swing of the submitted model over its Base Case window (0 - 0.28 s, spec section 6). */
export const DEFAULT_A2_CONSTRUCTION_RULE: A2GolferConstructionRule = {
  schema: "wscg_explorer.a2_rule.v2",
  pose_source: "canonical-joint-tree-forward-simulation",
  archive_role: "comparison-only",
  control: { mode: "BASE" },
  t_end_s: 0.28,
  dt_s: 1e-4,
  closure_tol_m: 1e-9,
  smoothing: "none",
  time_filtering: "none",
  geometry_style: "neutral-schematic",
  source_provenance:
    "Canonical WSCG joint tree from the submitted ZeroTorqueCFModel XML: world-fixed pivot, hip and torso revolutes, separate scapulae, 1-DOF shoulders, elbows and wrists (10 torque actuators) and 11 flexible shaft hinges.",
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

const positive = (value: number): boolean => typeof value === "number" && Number.isFinite(value) && value > 0;

export function validateA2ConstructionRule(rule: A2GolferConstructionRule): void {
  assertContract(!!rule && typeof rule === "object", "a2 rule: expected object");
  assertContract(rule.schema === "wscg_explorer.a2_rule.v2", "a2 rule: unsupported schema");
  assertContract(rule.pose_source === "canonical-joint-tree-forward-simulation", "a2 rule: poses must come from the canonical joint tree");
  assertContract(rule.archive_role === "comparison-only", "a2 rule: archived data may only be a comparison signal");
  assertContract(rule.smoothing === "none", "a2 rule: smoothing must be 'none'");
  assertContract(rule.time_filtering === "none", "a2 rule: time_filtering must be 'none'");
  assertContract(rule.geometry_style === "neutral-schematic", "a2 rule: neutral-schematic geometry required");
  assertContract(positive(rule.t_end_s) && positive(rule.dt_s) && rule.dt_s <= rule.t_end_s, "a2 rule: 0 < dt_s <= t_end_s required");
  assertContract(positive(rule.closure_tol_m), "a2 rule: closure_tol_m > 0 required");
  const control = rule.control;
  assertContract(control?.mode === "BASE" || (control?.mode === "ZTCF" && Number.isFinite(control.kill_time_s)), "a2 rule: control must be BASE or ZTCF with a finite kill time");
  const serialized = canonicalJson(rule);
  assertNoForbiddenPurchaseLinks(serialized);
  assertNoForbiddenAssetTokens(serialized);
}
