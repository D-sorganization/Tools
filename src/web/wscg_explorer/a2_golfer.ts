import { createHash } from "node:crypto";
import {
  WSCG_FRAME_COUNT,
  WscgContractError,
  canonicalJson,
  computeHandMidpointTrace,
  computeNetWrench,
  getReferenceFrameArrays,
  validateWscgFixtureAndManifest,
  type Vec3,
  type WscgExplorerFixture,
  type WscgFrame,
  type WscgManifest,
} from "./contracts";
import {
  A2_CAMERA_PRESETS,
  A2_DEGENERATE_POLE_EPS,
  A2_SIGNOFF_KEYFRAME_INDICES,
  DEFAULT_A2_CONSTRUCTION_RULE,
  assertContract,
  assertFiniteVec3,
  validateA2ConstructionRule,
  type A2ArmPose,
  type A2ArmSide,
  type A2CameraPreset,
  type A2FramePose,
  type A2GolferConstructionRule,
  type A2GripFailure,
  type A2KeyframeSnapshot,
  type A2OverlayEvaluation,
  type A2ProjectedKeyframe,
  type A2ReachFailure,
  type A2ValidationReport,
  type A2VisualSignoffManifest,
  type A2VisualSignoffRecord,
} from "./a2_contracts";

export * from "./a2_contracts";

const NEGATIVE_RADICAND_EPS = -1e-12;
const SVG_SCALE = 220;
const SVG_CENTER_X = 180;
const SVG_CENTER_Y_OVERHEAD = 130;
const SVG_CENTER_Y_ELEVATION = 350;
const KEYFRAME_LABELS: Record<number, string> = {
  0: "Address (0%)",
  35: "Early Downswing / Transition (25%)",
  70: "Mid-Downswing (50%)",
  121: "Late-Swing Couple Reversal (~86%)",
  140: "Finish / End (100%)",
};

interface A2FramePassState {
  reachFailures: A2ReachFailure[];
  gripFailures: A2GripFailure[];
  solvedPoses: A2FramePose[];
  maxGripErr: number;
  maxLeftRatio: number;
  maxRightRatio: number;
  minMargin: number;
  maxSegErr: number;
  reachPassed: number;
  gripPassed: number;
}

interface SvgSegmentStyle {
  stroke: string;
  width: number;
  segment: string;
}

function subVec3(a: Vec3, b: Vec3): Vec3 { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
function addVec3(a: Vec3, b: Vec3): Vec3 { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
function scaleVec3(v: Vec3, s: number): Vec3 { return [v[0] * s, v[1] * s, v[2] * s]; }
function dotVec3(a: Vec3, b: Vec3): number { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
function normVec3(v: Vec3): number { return Math.hypot(v[0], v[1], v[2]); }
function sha256Hex(text: string): string { return createHash("sha256").update(text, "utf8").digest("hex"); }

function normalizeOrZero(v: Vec3): Vec3 {
  const n = normVec3(v);
  return n > 0 ? [v[0] / n, v[1] / n, v[2] / n] : [0, 0, 0];
}

function orthogonalPoleUnit(axisUnit: Vec3, pole: Vec3): Vec3 {
  const candidates: Vec3[] = [pole, [0, 0, -1], [0, 1, 0], [1, 0, 0]];
  for (const candidate of candidates) {
    const projected = subVec3(candidate, scaleVec3(axisUnit, dotVec3(candidate, axisUnit)));
    const len = normVec3(projected);
    if (len > A2_DEGENERATE_POLE_EPS) return scaleVec3(projected, 1 / len);
  }
  throw new WscgContractError("orthogonalPoleUnit: unable to resolve swivel plane");
}

export function solveTwoBoneArmPose(
  shoulder: Vec3,
  targetHand: Vec3,
  rule: A2GolferConstructionRule,
  side: A2ArmSide,
): A2ArmPose {
  validateA2ConstructionRule(rule);
  assertFiniteVec3(shoulder, `${side}_shoulder`);
  assertFiniteVec3(targetHand, `${side}_hand`);
  const upperLen = rule.segments.upper_arm_length_m;
  const lowerLen = rule.segments.lower_arm_length_m;
  const minReach = Math.abs(lowerLen - upperLen);
  const maxReach = upperLen + lowerLen;
  const diff = subVec3(targetHand, shoulder);
  const dist = normVec3(diff);
  assertContract(dist > 0 && dist >= minReach && dist <= maxReach,
    `A2 reach violation (${side}): distance ${dist.toFixed(6)} m outside [${minReach.toFixed(6)}, ${maxReach.toFixed(6)}] m (no clamping allowed)`);
  const axisUnit = scaleVec3(diff, 1 / dist);
  const along = (upperLen * upperLen - lowerLen * lowerLen + dist * dist) / (2 * dist);
  const hSquared = upperLen * upperLen - along * along;
  assertContract(hSquared >= NEGATIVE_RADICAND_EPS, `A2 geometry violation (${side}): negative height squared ${hSquared}`);
  const height = Math.sqrt(Math.max(0, hSquared));
  const swivelUnit = orthogonalPoleUnit(axisUnit, side === "left" ? rule.left_elbow_pole : rule.right_elbow_pole);
  const elbow = addVec3(addVec3(shoulder, scaleVec3(axisUnit, along)), scaleVec3(swivelUnit, height));
  const handEndpoint = addVec3(elbow, scaleVec3(normalizeOrZero(subVec3(targetHand, elbow)), lowerLen));
  const upperErr = Math.abs(normVec3(subVec3(elbow, shoulder)) - upperLen);
  const lowerErr = Math.abs(normVec3(subVec3(handEndpoint, elbow)) - lowerLen);
  const gripErr = normVec3(subVec3(handEndpoint, targetHand));
  assertContract(upperErr <= rule.segment_length_tol_m, `A2 upper arm conservation failed (${side}): ${upperErr}`);
  assertContract(lowerErr <= rule.segment_length_tol_m, `A2 lower arm conservation failed (${side}): ${lowerErr}`);
  assertContract(gripErr <= rule.grip_registration_tol_m, `A2 grip registration failed (${side}): ${gripErr}`);
  return {
    shoulder: [...shoulder], elbow, hand_endpoint: handEndpoint,
    reach_m: dist, min_reach_m: minReach, max_reach_m: maxReach,
    reach_ratio: dist / maxReach, reach_margin_m: Math.min(maxReach - dist, dist - minReach),
    grip_error_m: gripErr, upper_length_err_m: upperErr, lower_length_err_m: lowerErr,
  };
}

export function solveA2FramePose(
  frame: WscgFrame,
  frameIndex: number,
  timeS: number,
  rule: A2GolferConstructionRule = DEFAULT_A2_CONSTRUCTION_RULE,
): A2FramePose {
  assertContract(Number.isInteger(frameIndex) && frameIndex >= 0 && frameIndex < WSCG_FRAME_COUNT, `frameIndex out of range: ${frameIndex}`);
  assertContract(typeof timeS === "number" && Number.isFinite(timeS), "timeS must be finite");
  const leftArm = solveTwoBoneArmPose(rule.anchors.left_shoulder, frame.left_hand, rule, "left");
  const rightArm = solveTwoBoneArmPose(rule.anchors.right_shoulder, frame.right_hand, rule, "right");
  const midpoint: Vec3 = [
    (frame.left_hand[0] + frame.right_hand[0]) / 2,
    (frame.left_hand[1] + frame.right_hand[1]) / 2,
    (frame.left_hand[2] + frame.right_hand[2]) / 2,
  ];
  const clubAxis: Vec3 = [frame.rotation_matrix[0][2], frame.rotation_matrix[1][2], frame.rotation_matrix[2][2]];
  return {
    frame_index: frameIndex, time_s: timeS,
    pelvis: [...rule.anchors.pelvis], mid_torso: [...rule.anchors.mid_torso], neck: [...rule.anchors.neck],
    left_arm: leftArm, right_arm: rightArm, hand_midpoint: midpoint, club_axis_hint: clubAxis,
  };
}

export function projectPointForPreset(point: Vec3, preset: A2CameraPreset): [number, number] {
  if (preset === "face-on") return [point[0], point[2]];
  if (preset === "down-the-line") return [point[1], point[2]];
  return [point[0], point[1]];
}

function buildProjectedKeyframe(pose: A2FramePose, preset: A2CameraPreset): A2ProjectedKeyframe {
  return {
    pelvis: projectPointForPreset(pose.pelvis, preset),
    neck: projectPointForPreset(pose.neck, preset),
    left_shoulder: projectPointForPreset(pose.left_arm.shoulder, preset),
    left_elbow: projectPointForPreset(pose.left_arm.elbow, preset),
    left_hand: projectPointForPreset(pose.left_arm.hand_endpoint, preset),
    right_shoulder: projectPointForPreset(pose.right_arm.shoulder, preset),
    right_elbow: projectPointForPreset(pose.right_arm.elbow, preset),
    right_hand: projectPointForPreset(pose.right_arm.hand_endpoint, preset),
  };
}

function buildKeyframeSnapshots(poses: A2FramePose[] | null): A2KeyframeSnapshot[] {
  if (!poses) return [];
  return A2_SIGNOFF_KEYFRAME_INDICES.map((frameIndex) => {
    const pose = poses[frameIndex];
    return {
      frame_index: frameIndex, time_s: pose.time_s,
      label: KEYFRAME_LABELS[frameIndex] ?? `Frame ${frameIndex}`,
      projections: {
        "face-on": buildProjectedKeyframe(pose, "face-on"),
        "down-the-line": buildProjectedKeyframe(pose, "down-the-line"),
        overhead: buildProjectedKeyframe(pose, "overhead"),
      },
    };
  });
}

function isVerifiedOwnerSignoff(
  signoff: A2VisualSignoffRecord,
  fixtureSha: string,
  ruleSha: string,
  report: A2ValidationReport,
): boolean {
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

function checkFrameArmReach(
  frame: WscgFrame,
  frameIndex: number,
  rule: A2GolferConstructionRule,
  side: A2ArmSide,
): A2ReachFailure | null {
  const shoulder = side === "left" ? rule.anchors.left_shoulder : rule.anchors.right_shoulder;
  const hand = side === "left" ? frame.left_hand : frame.right_hand;
  const minReach = Math.abs(rule.segments.lower_arm_length_m - rule.segments.upper_arm_length_m);
  const maxReach = rule.segments.upper_arm_length_m + rule.segments.lower_arm_length_m;
  const dist = normVec3(subVec3(hand, shoulder));
  if (!Number.isFinite(dist) || dist <= 0 || dist < minReach || dist > maxReach) {
    const reason = dist > maxReach ? "exceeds_arm_length" : "below_minimum_folded_reach";
    return { frame_index: frameIndex, side, distance_m: dist, min_reach_m: minReach, max_reach_m: maxReach, reason };
  }
  return null;
}

function runA2FrameChecks(fixture: WscgExplorerFixture, rule: A2GolferConstructionRule): A2FramePassState {
  const state: A2FramePassState = {
    reachFailures: [], gripFailures: [], solvedPoses: [],
    maxGripErr: 0, maxLeftRatio: 0, maxRightRatio: 0,
    minMargin: Number.POSITIVE_INFINITY, maxSegErr: 0, reachPassed: 0, gripPassed: 0,
  };
  for (let i = 0; i < fixture.frame_count; i += 1) {
    const frame = fixture.frames[i];
    const leftFail = checkFrameArmReach(frame, i, rule, "left");
    const rightFail = checkFrameArmReach(frame, i, rule, "right");
    if (leftFail) state.reachFailures.push(leftFail);
    if (rightFail) state.reachFailures.push(rightFail);
    if (leftFail || rightFail) continue;
    state.reachPassed += 1;
    const pose = solveA2FramePose(frame, i, fixture.time_s[i], rule);
    state.solvedPoses.push(pose);
    state.maxLeftRatio = Math.max(state.maxLeftRatio, pose.left_arm.reach_ratio);
    state.maxRightRatio = Math.max(state.maxRightRatio, pose.right_arm.reach_ratio);
    state.minMargin = Math.min(state.minMargin, pose.left_arm.reach_margin_m, pose.right_arm.reach_margin_m);
    state.maxSegErr = Math.max(
      state.maxSegErr, pose.left_arm.upper_length_err_m, pose.left_arm.lower_length_err_m,
      pose.right_arm.upper_length_err_m, pose.right_arm.lower_length_err_m,
    );
    const frameMaxGrip = Math.max(pose.left_arm.grip_error_m, pose.right_arm.grip_error_m);
    state.maxGripErr = Math.max(state.maxGripErr, frameMaxGrip);
    if (pose.left_arm.grip_error_m > rule.grip_registration_tol_m) {
      state.gripFailures.push({ frame_index: i, side: "left", grip_error_m: pose.left_arm.grip_error_m, tolerance_m: rule.grip_registration_tol_m });
    }
    if (pose.right_arm.grip_error_m > rule.grip_registration_tol_m) {
      state.gripFailures.push({ frame_index: i, side: "right", grip_error_m: pose.right_arm.grip_error_m, tolerance_m: rule.grip_registration_tol_m });
    }
    if (frameMaxGrip <= rule.grip_registration_tol_m) state.gripPassed += 1;
  }
  return state;
}

function buildValidationReport(frameCount: number, state: A2FramePassState): A2ValidationReport {
  const ok = state.reachFailures.length === 0 && state.gripFailures.length === 0 && state.solvedPoses.length === frameCount;
  const blockedReason = ok
    ? null
    : state.reachFailures.length > 0
      ? `A2 blocked: ${state.reachFailures.length} reach violation(s) (first at frame ${state.reachFailures[0].frame_index}, ${state.reachFailures[0].side} arm); A1 reference remains available.`
      : `A2 blocked: ${state.gripFailures.length} grip registration violation(s); A1 reference remains available.`;
  return {
    ok, blocked_reason: blockedReason, frames_checked: frameCount,
    grip_registered_count: state.gripPassed, reach_passed_count: state.reachPassed,
    max_grip_error_m: state.maxGripErr, max_left_reach_ratio: state.maxLeftRatio,
    max_right_reach_ratio: state.maxRightRatio,
    min_reach_margin_m: Number.isFinite(state.minMargin) ? state.minMargin : 0,
    max_segment_length_err_m: state.maxSegErr,
    reach_failures: state.reachFailures, grip_failures: state.gripFailures,
  };
}

export function evaluateA2GolferOverlay(
  fixture: WscgExplorerFixture,
  manifest: WscgManifest,
  rule: A2GolferConstructionRule = DEFAULT_A2_CONSTRUCTION_RULE,
  signoffInput?: A2VisualSignoffRecord,
): A2OverlayEvaluation {
  validateWscgFixtureAndManifest(fixture, manifest);
  validateA2ConstructionRule(rule);
  const ruleSha = sha256Hex(canonicalJson(rule));
  const beforeBytes = snapshotOverlayBytes(fixture);
  const state = runA2FrameChecks(fixture, rule);
  const bitIdentical = beforeBytes === snapshotOverlayBytes(fixture);
  assertContract(bitIdentical, "A2 evaluation mutated Phase 1 scientific overlay buffers");
  const report = buildValidationReport(fixture.frame_count, state);
  const signoff: A2VisualSignoffRecord = signoffInput ?? {
    status: "pending_owner_signoff", reviewer: null, reviewed_at: null,
    fixture_sha256: manifest.payload_sha256, rule_sha256: ruleSha,
    keyframes_verified: [], full_speed_verified: false,
    notes: "Awaiting Dieter Olson visual sign-off at canonical keyframes and full-speed playback.",
  };
  const defaultAllowed = isVerifiedOwnerSignoff(signoff, manifest.payload_sha256, ruleSha, report);
  const poses = report.ok ? state.solvedPoses : null;
  const signoffManifest: A2VisualSignoffManifest = {
    schema: "wscg_explorer.a2_signoff.v1", fixture_sha256: manifest.payload_sha256, rule_sha256: ruleSha,
    camera_presets: [...A2_CAMERA_PRESETS], keyframe_indices: [...A2_SIGNOFF_KEYFRAME_INDICES],
    validation: report, signoff, default_view_allowed: defaultAllowed,
    bit_identical_overlays_verified: bitIdentical, keyframes: buildKeyframeSnapshots(poses),
  };
  return { available: report.ok, rule, rule_sha256: ruleSha, report, poses, signoff_manifest: signoffManifest };
}

export function assertA2DefaultAllowed(evaluation: A2OverlayEvaluation): void {
  assertContract(evaluation.available && evaluation.report.ok, evaluation.report.blocked_reason ?? "A2 is unavailable");
  assertContract(
    evaluation.signoff_manifest.default_view_allowed,
    "A2 cannot become default without verified owner visual sign-off matching fixture and rule SHA-256 (A1 stays default)",
  );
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
  const pelvis = toSvgCoords(proj.pelvis, preset);
  const neck = toSvgCoords(proj.neck, preset);
  const lSh = toSvgCoords(proj.left_shoulder, preset);
  const lEl = toSvgCoords(proj.left_elbow, preset);
  const lHa = toSvgCoords(proj.left_hand, preset);
  const rSh = toSvgCoords(proj.right_shoulder, preset);
  const rEl = toSvgCoords(proj.right_elbow, preset);
  const rHa = toSvgCoords(proj.right_hand, preset);
  return [
    `<svg data-a2-svg data-camera-preset="${preset}" data-frame-index="${pose.frame_index}" viewBox="0 0 360 280" width="360" height="280" role="img" aria-label="Illustrative neutral golfer schematic (${preset}, frame ${pose.frame_index})">`,
    svgLine(pelvis, neck, { stroke: "#64748b", width: 6, segment: "torso" }),
    svgLine(lSh, rSh, { stroke: "#64748b", width: 5, segment: "shoulders" }),
    svgLine(lSh, lEl, { stroke: "#3b82f6", width: 4, segment: "left-upper-arm" }),
    svgLine(lEl, lHa, { stroke: "#60a5fa", width: 3.5, segment: "left-lower-arm" }),
    svgLine(rSh, rEl, { stroke: "#ef4444", width: 4, segment: "right-upper-arm" }),
    svgLine(rEl, rHa, { stroke: "#f87171", width: 3.5, segment: "right-lower-arm" }),
    `<circle data-marker="left-hand" cx="${lHa[0]}" cy="${lHa[1]}" r="4.5" fill="#1d4ed8" />`,
    `<circle data-marker="right-hand" cx="${rHa[0]}" cy="${rHa[1]}" r="4.5" fill="#b91c1c" />`,
    `</svg>`,
  ].join("");
}

export function formatA2MethodsFootnote(rule: A2GolferConstructionRule, ruleSha256: string): string {
  const s = rule.segments;
  const a = rule.anchors;
  return [
    `Deterministic A2 construction rule (${rule.schema}, SHA-256 ${ruleSha256}):`,
    `fixed stance-frame shoulder anchors L=[${a.left_shoulder.join(", ")}] m, R=[${a.right_shoulder.join(", ")}] m;`,
    `fixed segment lengths upper_arm=${s.upper_arm_length_m} m, lower_arm=${s.lower_arm_length_m} m, upper_torso=${s.upper_torso_length_m} m, lower_torso=${s.lower_torso_length_m} m;`,
    `fixed elbow swivel poles L=[${rule.left_elbow_pole.join(", ")}], R=[${rule.right_elbow_pole.join(", ")}];`,
    `smoothing=${rule.smoothing}, time_filtering=${rule.time_filtering}, geometry=${rule.geometry_style}.`,
    rule.source_provenance,
  ].join(" ");
}
