/**
 * Plane Tilts Lab Phase 1b visuals: hand/clubhead traces, a 3-D plane
 * axis guide, and the panel-approved visual-only club meshes (#6385,
 * parent #6383, Panel th_bba5775c13e7).
 *
 * Meshes here are display-only: inertia always comes from
 * `clubAssemblyMassProperties`, never from mesh geometry. The held
 * `driver-head-460cc.xml` (UD#16429) is excluded and the staged
 * `driver_460cc_v2/v3` candidates (UD#16387) stay hidden.
 */

import type { Vec3 } from "./impactPhysics";
import { applyRotation, multiplyRotations, rodrigues } from "./rotation";

export interface PlaneTiltsDeg {
  yawDeg: number;
  sideTiltDeg: number;
  forwardTiltDeg: number;
}

export interface SwingTraceSample {
  readonly t: number;
  readonly position: Vec3;
  readonly joints: readonly Vec3[];
}

export interface PathTraces {
  readonly handPathM: Vec3[];
  readonly clubheadPathM: Vec3[];
  readonly handSampleCount: number;
  readonly clubheadSampleCount: number;
}

export type PlaneAxisName = "target" | "up" | "right";

export interface PlaneAxis {
  readonly name: PlaneAxisName;
  readonly direction: Vec3;
  readonly tip: Vec3;
}

export interface PlaneAxisGuide {
  readonly origin: Vec3;
  readonly lengthM: number;
  readonly axes: PlaneAxis[];
}

const DEG_TO_RAD = Math.PI / 180;
const BASE_AXES: ReadonlyArray<{ name: PlaneAxisName; direction: Vec3 }> = [
  { name: "target", direction: [1, 0, 0] },
  { name: "up", direction: [0, 1, 0] },
  { name: "right", direction: [0, 0, 1] },
];

function requireFinite(value: number, label: string): void {
  if (!Number.isFinite(value)) throw new RangeError(`${label} must be finite`);
}

function requirePoint(point: readonly number[], label: string): Vec3 {
  // Array.some skips holes, which would leave an undefined coordinate in the snapshot.
  if (!Array.isArray(point) || point.length !== 3
    || ![point[0], point[1], point[2]].every(Number.isFinite)) {
    throw new RangeError(`${label} must contain three finite components`);
  }
  return Object.freeze([point[0], point[1], point[2]]) as Vec3;
}

function addScaled(origin: Vec3, direction: Vec3, scale: number): Vec3 {
  // Finite operands can still place a tip outside the float64 range.
  return requirePoint([
    origin[0] + direction[0] * scale,
    origin[1] + direction[1] * scale,
    origin[2] + direction[2] * scale,
  ], "axis tip");
}

/** Hand and clubhead paths travelled up to `upToTimeS` (whole run if omitted). */
export function buildPathTraces(
  samples: readonly SwingTraceSample[],
  upToTimeS?: number,
): PathTraces {
  if (samples.length === 0) throw new RangeError("samples must be non-empty");
  if (upToTimeS !== undefined) {
    requireFinite(upToTimeS, "upToTimeS");
    if (upToTimeS < 0) throw new RangeError("upToTimeS must be nonnegative");
  }
  const handPathM: Vec3[] = [];
  const clubheadPathM: Vec3[] = [];
  for (const sample of samples) {
    requireFinite(sample.t, "sample t");
    if (upToTimeS !== undefined && sample.t > upToTimeS) continue;
    clubheadPathM.push(requirePoint(sample.position, "clubhead position"));
    // Joints run pivot -> ... -> hand -> clubhead, so the hand is the
    // penultimate joint. Manual samples carry no joints (empty trace).
    if (sample.joints.length >= 2) {
      handPathM.push(requirePoint(sample.joints[sample.joints.length - 2], "hand joint"));
    }
  }
  return Object.freeze({
    handPathM, clubheadPathM,
    handSampleCount: handPathM.length,
    clubheadSampleCount: clubheadPathM.length,
  });
}

/**
 * Orthonormal plane frame: yaw about up, then side tilt about target,
 * then forward tilt about right (app frame x=target, y=up, z=right).
 */
export function buildPlaneAxisGuide(
  tilts: PlaneTiltsDeg,
  origin: Vec3 = [0, 0, 0],
  lengthM = 1,
): PlaneAxisGuide {
  requireFinite(tilts.yawDeg, "yawDeg");
  requireFinite(tilts.sideTiltDeg, "sideTiltDeg");
  requireFinite(tilts.forwardTiltDeg, "forwardTiltDeg");
  requireFinite(lengthM, "lengthM");
  if (lengthM <= 0) throw new RangeError("lengthM must be positive");
  const safeOrigin = requirePoint(origin, "origin");
  const yaw = rodrigues([0, 1, 0], tilts.yawDeg * DEG_TO_RAD);
  const side = rodrigues([1, 0, 0], tilts.sideTiltDeg * DEG_TO_RAD);
  const forward = rodrigues([0, 0, 1], tilts.forwardTiltDeg * DEG_TO_RAD);
  const rotation = multiplyRotations(yaw, multiplyRotations(side, forward));
  const axes = BASE_AXES.map(({ name, direction }) => {
    const rotated = Object.freeze(applyRotation(rotation, direction)) as Vec3;
    return Object.freeze({
      name, direction: rotated, tip: addScaled(safeOrigin, rotated, lengthM),
    });
  });
  return Object.freeze({ origin: safeOrigin, lengthM, axes });
}

export interface ApprovedVisualClubMesh {
  readonly id: "driver-10.5" | "iron-7";
  readonly clubName: string;
  readonly fileName: string | null;
  readonly visualOnly: true;
}

export const APPROVED_VISUAL_CLUB_MESHES: readonly ApprovedVisualClubMesh[] = Object.freeze([
  Object.freeze({
    id: "driver-10.5", clubName: "Driver 10.5°",
    fileName: "gs3dx_driver_head.stl", visualOnly: true,
  }),
  Object.freeze({
    id: "iron-7", clubName: "7-Iron",
    fileName: null, visualOnly: true,
  }),
]);

const EXCLUDED_OR_HIDDEN_PATTERNS: readonly RegExp[] = [
  /driver-head-460cc\.xml$/i, // UD#16429 HOLD
  /driver[_-]460cc[_-]?v[23]\b/i, // UD#16387 staged candidates: hidden
];

export function isExcludedOrHiddenClubMesh(name: string): boolean {
  return EXCLUDED_OR_HIDDEN_PATTERNS.some((pattern) => pattern.test(name.trim()));
}

/** Approved mesh by id, file name or club name; excluded/hidden names never match. */
export function findApprovedVisualMesh(key: string): ApprovedVisualClubMesh | undefined {
  const needle = key.trim().toLowerCase();
  if (needle === "" || isExcludedOrHiddenClubMesh(key)) return undefined;
  return APPROVED_VISUAL_CLUB_MESHES.find((mesh) =>
    mesh.id.toLowerCase() === needle
    || mesh.clubName.toLowerCase() === needle
    || mesh.fileName?.toLowerCase() === needle);
}

export function visualOnlyMeshLabel(mesh: ApprovedVisualClubMesh): string {
  const asset = mesh.fileName ? ` (${mesh.fileName})` : "";
  return `Visual-only mesh${asset} — does not drive inertia`;
}
