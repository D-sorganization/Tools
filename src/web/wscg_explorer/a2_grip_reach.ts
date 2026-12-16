import { WscgContractError, type Vec3, type WscgExplorerFixture } from "./contracts";
import type { WscgCanonicalModel } from "./a2_canonical_model";
import type { A2FramePose } from "./a2_contracts";

/**
 * Grip/reach checks for the A2 canonical-model golfer (Tools#6390 Phase 2).
 * Grip: both wrists sit on the club grip, separated by the XML grip offset.
 * Reach: no shoulder-to-wrist distance exceeds upper arm + forearm (XML lengths).
 * Archived hand positions only produce comparison gaps; they never change the verdict.
 */
export type A2Side = "left" | "right";
export type A2PerSide = Record<A2Side, number>;
type ArchiveHands = Pick<WscgExplorerFixture["frames"][number], "left_hand" | "right_hand">;

export interface A2GripReachSpec {
  grip_separation_m: number;
  upper_arm_m: A2PerSide;
  forearm_m: A2PerSide;
  tol_m: number;
}

export interface A2GripReachReport {
  ok: boolean;
  frames_checked: number;
  grip_ok_count: number;
  reach_ok_count: number;
  max_grip_separation_err_m: number;
  max_reach_ratio: A2PerSide;
  archive_role: "comparison-only";
  archive_grip_max_gap_m: A2PerSide;
  violations: string[];
}

/** Geometric tolerance: far above the 1e-9 m loop-closure tolerance, far below any visible slip. */
const GRIP_REACH_TOL_M = 1e-6;
const SIDES: readonly A2Side[] = ["left", "right"];

function need(condition: boolean, message: string): void {
  if (!condition) throw new WscgContractError(`grip/reach: ${message}`);
}

function distance(a: Vec3, b: Vec3): number {
  return Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
}

function attachLength(model: WscgCanonicalModel, linkName: string): number {
  const link = model.links.find((candidate) => candidate.name === linkName);
  need(link !== undefined, `model link ${linkName} missing`);
  return Math.hypot(link!.attach_m[0], link!.attach_m[1]);
}

/** Lengths come from the joint tree: each child's attach offset is its parent segment's length. */
export function gripReachSpecFromModel(model: WscgCanonicalModel): A2GripReachSpec {
  const handLink: Record<A2Side, string> = { left: model.closure.club_link, right: model.closure.arm_link };
  return {
    grip_separation_m: model.closure.club_offset_m,
    upper_arm_m: { left: attachLength(model, "left_forearm"), right: attachLength(model, "right_forearm") },
    forearm_m: { left: attachLength(model, handLink.left), right: attachLength(model, handLink.right) },
    tol_m: GRIP_REACH_TOL_M,
  };
}

function validateInputs(poses: A2FramePose[], archive: ArchiveHands[], spec: A2GripReachSpec): void {
  need(Array.isArray(poses) && poses.length > 0, "at least one pose required");
  need(Array.isArray(archive) && archive.length >= poses.length, "archive must cover every pose frame");
  need(Number.isFinite(spec.tol_m) && spec.tol_m > 0, "tol_m > 0 required");
  need(Number.isFinite(spec.grip_separation_m) && spec.grip_separation_m > 0, "grip_separation_m > 0 required");
  for (const side of SIDES) {
    need(spec.upper_arm_m[side] > 0 && spec.forearm_m[side] > 0, `${side} arm lengths must be positive`);
  }
}

/** Runs grip and reach checks on every pose; archive hands feed comparison gaps only. */
export function computeA2GripReachChecks(poses: A2FramePose[], archive: ArchiveHands[], spec: A2GripReachSpec): A2GripReachReport {
  validateInputs(poses, archive, spec);
  const report: A2GripReachReport = {
    ok: true, frames_checked: poses.length, grip_ok_count: 0, reach_ok_count: 0, max_grip_separation_err_m: 0,
    max_reach_ratio: { left: 0, right: 0 }, archive_role: "comparison-only",
    archive_grip_max_gap_m: { left: 0, right: 0 }, violations: [],
  };
  poses.forEach((pose, index) => {
    const p = pose.points;
    const gripErr = Math.abs(distance(p.left_wrist, p.right_wrist) - spec.grip_separation_m);
    report.max_grip_separation_err_m = Math.max(report.max_grip_separation_err_m, gripErr);
    if (gripErr <= spec.tol_m) report.grip_ok_count += 1;
    else report.violations.push(`frame ${pose.frame_index}: hands off grip by ${gripErr.toExponential(2)} m`);
    let reachOk = true;
    for (const side of SIDES) {
      const limit = spec.upper_arm_m[side] + spec.forearm_m[side];
      const reach = distance(p[`${side}_shoulder`], p[`${side}_wrist`]);
      report.max_reach_ratio[side] = Math.max(report.max_reach_ratio[side], reach / limit);
      if (reach > limit + spec.tol_m) {
        reachOk = false;
        report.violations.push(`frame ${pose.frame_index}: ${side} arm reach ${reach.toFixed(4)} m exceeds ${limit.toFixed(4)} m`);
      }
      const archived = archive[index][`${side}_hand`];
      report.archive_grip_max_gap_m[side] = Math.max(report.archive_grip_max_gap_m[side], distance(p[`${side}_wrist`], archived));
    }
    if (reachOk) report.reach_ok_count += 1;
  });
  report.ok = report.violations.length === 0;
  return report;
}
