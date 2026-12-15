import { WscgContractError, type Vec3 } from "./contracts";
import { WSCG_IN_M, WSCG_SHAFT_HINGE_COUNT, type WscgCanonicalModel } from "./a2_canonical_model";

export type Vec2 = [number, number];
export interface LinkFrame { origin: Vec2; angle: number; }
/** Per link: its parent index (-1 for the root) and coordinate index. */
interface TreeIndex { parent: number[]; coordinate: number[]; path: number[][]; byName: Map<string, number>; }

const treeCache = new WeakMap<WscgCanonicalModel, TreeIndex>();

export function treeIndex(model: WscgCanonicalModel): TreeIndex {
  const cached = treeCache.get(model);
  if (cached) return cached;
  const byName = new Map(model.links.map((link, i) => [link.name, i] as const));
  const parent = model.links.map((link) => (link.parent === null ? -1 : (byName.get(link.parent) ?? -1)));
  const coordinate = model.links.map((link) => model.coordinates.indexOf(link.coordinate));
  const path: number[][] = [];
  parent.forEach((p, i) => { path[i] = p < 0 ? [i] : [...path[p], i]; });
  const index = { parent, coordinate, path, byName };
  treeCache.set(model, index);
  return index;
}

export function linkIndex(model: WscgCanonicalModel, name: string): number {
  const index = treeIndex(model).byName.get(name);
  if (index === undefined) throw new WscgContractError(`unknown link: ${name}`);
  return index;
}

function rotate(angle: number, v: Vec2): Vec2 {
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  return [c * v[0] - s * v[1], s * v[0] + c * v[1]];
}

/** Planar frames of every link from joint coordinates only (no archived data). */
export function linkFrames(model: WscgCanonicalModel, q: ArrayLike<number>): LinkFrame[] {
  if (q.length !== model.coordinates.length) throw new WscgContractError("linkFrames: q length mismatch");
  const { parent, coordinate } = treeIndex(model);
  const frames: LinkFrame[] = [];
  model.links.forEach((link, i) => {
    const qi = q[coordinate[i]];
    if (!Number.isFinite(qi)) throw new WscgContractError(`linkFrames: non-finite ${link.coordinate}`);
    if (parent[i] < 0) {
      frames.push({ origin: [0, 0], angle: model.plane.base_angle_rad + qi });
      return;
    }
    const up = frames[parent[i]];
    const offset = rotate(up.angle, link.attach_m);
    frames.push({ origin: [up.origin[0] + offset[0], up.origin[1] + offset[1]], angle: up.angle + link.angle_offset_rad + qi });
  });
  return frames;
}

export function pointOnLink(frames: LinkFrame[], link: number, alongM: number): Vec2 {
  const frame = frames[link];
  return [frame.origin[0] + alongM * Math.cos(frame.angle), frame.origin[1] + alongM * Math.sin(frame.angle)];
}

/** Sparse planar Jacobian of a point on `link`: one (coordinate, dx, dy) entry per ancestor joint. */
export function pointJacobian(model: WscgCanonicalModel, frames: LinkFrame[], link: number, p: Vec2): Array<[number, number, number]> {
  const { path, coordinate } = treeIndex(model);
  return path[link].map((a) => [coordinate[a], -(p[1] - frames[a].origin[1]), p[0] - frames[a].origin[0]]);
}

/** Absolute angular velocity of each link. */
export function linkOmegas(model: WscgCanonicalModel, v: ArrayLike<number>): number[] {
  const { parent, coordinate } = treeIndex(model);
  const omega: number[] = [];
  parent.forEach((p, i) => { omega.push((p < 0 ? 0 : omega[p]) + v[coordinate[i]]); });
  return omega;
}

/** Velocity-product (q-ddot = 0) acceleration of a point on `link`. */
export function biasAcceleration(model: WscgCanonicalModel, frames: LinkFrame[], omega: number[], link: number, p: Vec2): Vec2 {
  const { path } = treeIndex(model);
  const chain = path[link];
  let ax = 0;
  let ay = 0;
  chain.forEach((a, k) => {
    const next = k + 1 < chain.length ? frames[chain[k + 1]].origin : p;
    const w2 = omega[a] * omega[a];
    ax -= w2 * (next[0] - frames[a].origin[0]);
    ay -= w2 * (next[1] - frames[a].origin[1]);
  });
  return [ax, ay];
}

export interface ClosureTerms { residual: number[]; rows: number[][]; bias: number[]; }

/** Right wrist frame must coincide with the club's right-hand grip frame (2 position + 1 angle). */
export function closureTerms(model: WscgCanonicalModel, frames: LinkFrame[], v?: ArrayLike<number>): ClosureTerms {
  const arm = linkIndex(model, model.closure.arm_link);
  const club = linkIndex(model, model.closure.club_link);
  const pa = frames[arm].origin;
  const pc = pointOnLink(frames, club, model.closure.club_offset_m);
  const n = model.coordinates.length;
  const rows = [new Array<number>(n).fill(0), new Array<number>(n).fill(0), new Array<number>(n).fill(0)];
  const add = (entries: Array<[number, number, number]>, sign: number): void => {
    for (const [c, dx, dy] of entries) { rows[0][c] += sign * dx; rows[1][c] += sign * dy; rows[2][c] += sign; }
  };
  add(pointJacobian(model, frames, arm, pa), 1);
  add(pointJacobian(model, frames, club, pc), -1);
  const twist = frames[arm].angle - frames[club].angle;
  const residual = [pa[0] - pc[0], pa[1] - pc[1], Math.atan2(Math.sin(twist), Math.cos(twist))];
  if (!v) return { residual, rows, bias: [0, 0, 0] };
  const omega = linkOmegas(model, v);
  const ba = biasAcceleration(model, frames, omega, arm, pa);
  const bc = biasAcceleration(model, frames, omega, club, pc);
  return { residual, rows, bias: [ba[0] - bc[0], ba[1] - bc[1], 0] };
}

export function closureResidual(model: WscgCanonicalModel, q: ArrayLike<number>): number {
  const r = closureTerms(model, linkFrames(model, q)).residual;
  return Math.hypot(r[0], r[1], r[2]);
}

export interface WscgWorldPoints {
  pivot: Vec3; spine_top: Vec3; scapula_base: Vec3; left_shoulder: Vec3; left_elbow: Vec3; left_wrist: Vec3;
  right_shoulder: Vec3; right_elbow: Vec3; right_wrist: Vec3; hands_midpoint: Vec3; grip_butt: Vec3; clubhead: Vec3;
}

function toWorld(model: WscgCanonicalModel, p: Vec2, height: number): Vec3 {
  const { e1, e2, normal } = model.plane;
  return [0, 1, 2].map((k) => p[0] * e1[k] + p[1] * e2[k] + height * normal[k]) as Vec3;
}

/** World-frame anatomical and club points from the joint tree (spine pivot at the world origin). */
export function worldPoints(model: WscgCanonicalModel, q: ArrayLike<number>): WscgWorldPoints {
  const frames = linkFrames(model, q);
  const h = model.plane.arm_plane_height_m;
  const at = (name: string, along = 0): Vec3 => toWorld(model, pointOnLink(frames, linkIndex(model, name), along), h);
  const tip = model.links[linkIndex(model, `shaft_seg${WSCG_SHAFT_HINGE_COUNT + 1}`)];
  const club = model.closure.club_offset_m;
  return {
    pivot: [0, 0, 0], spine_top: toWorld(model, [0, 0], h), scapula_base: at("left_girdle"),
    left_shoulder: at("left_upper_arm"), left_elbow: at("left_forearm"), left_wrist: at("grip"),
    right_shoulder: at("right_upper_arm"), right_elbow: at("right_forearm"), right_wrist: at("right_hand"),
    hands_midpoint: at("grip", club / 2), grip_butt: at("grip", -2 * WSCG_IN_M),
    clubhead: at(tip.name, tip.bodies[tip.bodies.length - 1].com_m),
  };
}
