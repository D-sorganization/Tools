import { WscgContractError } from "./contracts";
import { WSCG_ACTUATOR_IDS, type WscgActuatorId, type WscgCanonicalModel } from "./a2_canonical_model";
import {
  biasAcceleration, closureResidual, closureTerms, linkFrames, linkIndex, linkOmegas,
  pointJacobian, pointOnLink, worldPoints, type LinkFrame, type WscgWorldPoints,
} from "./a2_kinematics";

/** BASE applies all 10 torques; ZTCF zeroes them from `kill_time_s` (shaft flex and gravity stay). */
export type WscgControl = { mode: "BASE" } | { mode: "ZTCF"; kill_time_s: number };
export interface WscgState { q: number[]; v: number[]; }
export interface WscgSimulationSample {
  t_s: number; q: number[]; points: WscgWorldPoints; closure_error_m: number;
  shaft_bend_rad: number; actuator_torques: Record<WscgActuatorId, number>;
}
export interface WscgSimulationOptions { t_end_s: number; dt_s: number; sample_times_s: readonly number[]; }
export interface WscgSimulation { control: WscgControl; dt_s: number; samples: WscgSimulationSample[]; }

const CLOSURE_TOL = 1e-13;
const PROJECTION_ITERATIONS = 4;
const SAMPLE_EPS_S = 1e-12;

function need(condition: boolean, message: string): void {
  if (!condition) throw new WscgContractError(message);
}

function assertState(model: WscgCanonicalModel, q: ArrayLike<number>, v: ArrayLike<number>): void {
  const n = model.coordinates.length;
  need(q.length === n && v.length === n, "state: q and v must match the 21 canonical coordinates");
}

function assertControl(control: WscgControl): void {
  need(control?.mode === "BASE" || (control?.mode === "ZTCF" && Number.isFinite(control.kill_time_s)), "control: BASE or ZTCF with finite kill_time_s");
}

function actuatorGate(model: WscgCanonicalModel, id: WscgActuatorId, control: WscgControl, t: number): number {
  const killable = model.actuators[id].xml_kill_gated || model.ztcf_kills_scapulae;
  return killable && control.mode === "ZTCF" && t >= control.kill_time_s ? 0 : 1;
}

/** XML RJM Inputs torque laws (system_841), gated by the ZTCF kill switch. */
export function actuatorTorques(model: WscgCanonicalModel, control: WscgControl, t: number, q: ArrayLike<number>, v: ArrayLike<number>): Record<WscgActuatorId, number> {
  assertControl(control);
  assertState(model, q, v);
  need(Number.isFinite(t), "actuatorTorques: finite t required");
  const out = {} as Record<WscgActuatorId, number>;
  for (const id of WSCG_ACTUATOR_IDS) {
    const law = model.actuators[id];
    const c = model.coordinates.indexOf(law.coordinate);
    const drive = law.offset_n_m + law.slope_n_m_per_s * t - law.damping_n_m_s_per_rad * v[c] - law.stiffness_n_m_per_rad * q[c];
    const gate = actuatorGate(model, id, control, t);
    out[id] = gate === 0 ? 0 : model.torque_gain * gate * drive;
  }
  return out;
}

interface PassiveTerms { tau: number[]; k: number[]; c: number[]; }

function passiveTerms(model: WscgCanonicalModel, q: ArrayLike<number>, v: ArrayLike<number>): PassiveTerms {
  const n = model.coordinates.length;
  const out: PassiveTerms = { tau: new Array<number>(n).fill(0), k: new Array<number>(n).fill(0), c: new Array<number>(n).fill(0) };
  model.shaft.stiffness_n_m_per_rad.forEach((stiffness, i) => {
    const j = model.coordinates.indexOf(`shaft_h${i + 1}`);
    out.tau[j] = -stiffness * q[j] - model.shaft.damping_n_m_s_per_rad * v[j];
    out.k[j] = stiffness;
    out.c[j] = model.shaft.damping_n_m_s_per_rad;
  });
  for (const [id, stop] of Object.entries(model.limits)) {
    const j = model.coordinates.indexOf(id);
    const below = stop.lower_rad - q[j];
    const above = q[j] - stop.upper_rad;
    if (below <= 0 && above <= 0) continue;
    const lower = below > 0;
    const depth = lower ? below : above;
    const ramp = Math.min(depth / (lower ? stop.lower_width_rad : stop.upper_width_rad), 1);
    const stiffness = lower ? stop.lower_stiffness : stop.upper_stiffness;
    const damping = (lower ? stop.lower_damping : stop.upper_damping) * ramp;
    out.tau[j] += (lower ? 1 : -1) * stiffness * depth - damping * v[j];
    out.k[j] += stiffness;
    out.c[j] += damping;
  }
  return out;
}

/** Shaft flex springs/dampers (Shaft Parameters) plus the two enabled joint limit stops. */
export function springAndLimitTorques(model: WscgCanonicalModel, q: ArrayLike<number>, v: ArrayLike<number>): number[] {
  assertState(model, q, v);
  return passiveTerms(model, q, v).tau;
}

function solveDense(a: number[][], b: number[]): number[] {
  const n = b.length;
  for (let col = 0; col < n; col += 1) {
    let pivot = col;
    for (let r = col + 1; r < n; r += 1) if (Math.abs(a[r][col]) > Math.abs(a[pivot][col])) pivot = r;
    need(Math.abs(a[pivot][col]) > 1e-300, "dynamics: singular system");
    [a[col], a[pivot]] = [a[pivot], a[col]];
    [b[col], b[pivot]] = [b[pivot], b[col]];
    for (let r = col + 1; r < n; r += 1) {
      const factor = a[r][col] / a[col][col];
      if (factor === 0) continue;
      for (let k = col; k < n; k += 1) a[r][k] -= factor * a[col][k];
      b[r] -= factor * b[col];
    }
  }
  const x = new Array<number>(n).fill(0);
  for (let r = n - 1; r >= 0; r -= 1) {
    let sum = b[r];
    for (let k = r + 1; k < n; k += 1) sum -= a[r][k] * x[k];
    x[r] = sum / a[r][r];
  }
  return x;
}

/** Mass matrix and gravity minus velocity-product forces, summed over every body of the tree. */
function massAndForces(model: WscgCanonicalModel, frames: LinkFrame[], omega: number[]): { m: number[][]; f: number[] } {
  const n = model.coordinates.length;
  const m = Array.from({ length: n }, () => new Array<number>(n).fill(0));
  const f = new Array<number>(n).fill(0);
  const [gx, gy] = model.plane.gravity_in_plane_m_s2;
  model.links.forEach((link, i) => {
    for (const body of link.bodies) {
      const p = pointOnLink(frames, i, body.com_m);
      const jac = pointJacobian(model, frames, i, p);
      const [bx, by] = biasAcceleration(model, frames, omega, i, p);
      for (const [ci, dxi, dyi] of jac) {
        f[ci] += body.mass_kg * (dxi * (gx - bx) + dyi * (gy - by));
        for (const [cj, dxj, dyj] of jac) m[ci][cj] += body.mass_kg * (dxi * dxj + dyi * dyj) + body.inertia_kg_m2;
      }
    }
  });
  return { m, f };
}

function projectRows(rows: number[][], residual: number[]): number[] {
  const gram = rows.map((ri) => rows.map((rj) => ri.reduce((acc, value, k) => acc + value * rj[k], 0)));
  const mu = solveDense(gram, [...residual]);
  return rows[0].map((_, k) => rows.reduce((acc, row, r) => acc + row[k] * mu[r], 0));
}

/** Enforce the right-wrist/club closure on positions, then on velocities (minimum-norm). */
function projectOntoClosure(model: WscgCanonicalModel, state: WscgState): void {
  for (let it = 0; it < PROJECTION_ITERATIONS; it += 1) {
    const terms = closureTerms(model, linkFrames(model, state.q));
    if (Math.hypot(...terms.residual) < CLOSURE_TOL) break;
    const dq = projectRows(terms.rows, terms.residual);
    state.q = state.q.map((value, k) => value - dq[k]);
  }
  const rows = closureTerms(model, linkFrames(model, state.q)).rows;
  const dv = projectRows(rows, rows.map((row) => row.reduce((acc, value, k) => acc + value * state.v[k], 0)));
  state.v = state.v.map((value, k) => value - dv[k]);
}

/** One linearly implicit step: springs/dampers implicit, closure enforced at velocity level. */
function stepState(model: WscgCanonicalModel, control: WscgControl, t: number, h: number, state: WscgState): WscgState {
  const n = model.coordinates.length;
  const frames = linkFrames(model, state.q);
  const { m, f } = massAndForces(model, frames, linkOmegas(model, state.v));
  const passive = passiveTerms(model, state.q, state.v);
  const tau = actuatorTorques(model, control, t, state.q, state.v);
  for (const id of WSCG_ACTUATOR_IDS) {
    const law = model.actuators[id];
    const c = model.coordinates.indexOf(law.coordinate);
    const gain = model.torque_gain * actuatorGate(model, id, control, t);
    f[c] += tau[id];
    passive.k[c] += gain * law.stiffness_n_m_per_rad;
    passive.c[c] += gain * law.damping_n_m_s_per_rad;
  }
  const closure = closureTerms(model, frames, state.v);
  const kkt = Array.from({ length: n + 3 }, () => new Array<number>(n + 3).fill(0));
  const rhs = new Array<number>(n + 3).fill(0);
  for (let i = 0; i < n; i += 1) {
    for (let j = 0; j < n; j += 1) kkt[i][j] = m[i][j];
    kkt[i][i] += h * passive.c[i] + h * h * passive.k[i];
    rhs[i] = h * (f[i] + passive.tau[i] - h * passive.k[i] * state.v[i]);
    for (let r = 0; r < 3; r += 1) { kkt[i][n + r] = closure.rows[r][i]; kkt[n + r][i] = closure.rows[r][i]; }
  }
  for (let r = 0; r < 3; r += 1) rhs[n + r] = -closure.rows[r].reduce((acc, value, k) => acc + value * state.v[k], 0) - h * closure.bias[r];
  const dv = solveDense(kkt, rhs);
  const v = state.v.map((value, k) => value + dv[k]);
  const next = { q: state.q.map((value, k) => value + h * v[k]), v };
  projectOntoClosure(model, next);
  return next;
}

function wrapPi(angle: number): number {
  return Math.atan2(Math.sin(angle), Math.cos(angle));
}

/** Simscape-style assembly: targets from the XML, right-arm loop closed onto the model's own grip. */
export function assembleInitialState(model: WscgCanonicalModel): WscgState {
  const idx = (id: string): number => model.coordinates.indexOf(id);
  const q = model.coordinates.map((id) => model.initial[id].position_rad ?? 0);
  const v = model.coordinates.map((id) => model.initial[id].velocity_rad_s ?? 0);
  const frames = linkFrames(model, q);
  const shoulder = frames[linkIndex(model, "right_upper_arm")].origin;
  const grip = linkIndex(model, model.closure.club_link);
  const goal = pointOnLink(frames, grip, model.closure.club_offset_m);
  const upper = model.links[linkIndex(model, "right_forearm")].attach_m[0];
  const fore = model.links[linkIndex(model, "right_hand")].attach_m[0];
  const dist = Math.hypot(goal[0] - shoulder[0], goal[1] - shoulder[1]);
  need(dist < upper + fore && dist > Math.abs(upper - fore), "assembly: right arm cannot close onto the grip");
  const base = Math.atan2(goal[1] - shoulder[1], goal[0] - shoulder[0]);
  const spread = Math.acos((upper * upper + dist * dist - fore * fore) / (2 * upper * dist));
  const girdle = frames[linkIndex(model, "right_girdle")].angle;
  const preferred = model.initial.right_shoulder.position_rad ?? 0;
  const options = [base + spread, base - spread].map((upperAngle) => {
    const elbow = [shoulder[0] + upper * Math.cos(upperAngle), shoulder[1] + upper * Math.sin(upperAngle)];
    const foreAngle = Math.atan2(goal[1] - elbow[1], goal[0] - elbow[0]);
    const rs = wrapPi(upperAngle - girdle);
    const re = wrapPi(foreAngle - upperAngle);
    return { rs, re, rw: wrapPi(frames[grip].angle - (girdle + rs + re)) };
  }).sort((a, b) => Math.abs(wrapPi(a.rs - preferred)) - Math.abs(wrapPi(b.rs - preferred)));
  q[idx("right_shoulder")] = options[0].rs;
  q[idx("right_elbow")] = options[0].re;
  q[idx("right_wrist")] = options[0].rw;
  const state = { q, v };
  projectOntoClosure(model, state);
  return state;
}

function sampleOf(model: WscgCanonicalModel, control: WscgControl, t: number, state: WscgState): WscgSimulationSample {
  const shaft = model.coordinates.map((id, k) => (id.startsWith("shaft") ? state.q[k] : 0)).reduce((a, b) => a + b, 0);
  return {
    t_s: t, q: [...state.q], points: worldPoints(model, state.q), closure_error_m: closureResidual(model, state.q),
    shaft_bend_rad: shaft, actuator_torques: actuatorTorques(model, control, t, state.q, state.v),
  };
}

/** Forward simulation of the canonical tree; poses come only from the model's joint coordinates. */
export function simulateCanonicalSwing(model: WscgCanonicalModel, control: WscgControl, options: WscgSimulationOptions): WscgSimulation {
  assertControl(control);
  const { t_end_s: tEnd, dt_s: dt, sample_times_s: times } = options;
  need(Number.isFinite(tEnd) && tEnd > 0 && Number.isFinite(dt) && dt > 0 && dt <= tEnd, "simulate: 0 < dt <= t_end required");
  need(times.length > 0 && times.every((t, k) => t >= 0 && t <= tEnd + SAMPLE_EPS_S && (k === 0 || t >= times[k - 1])), "simulate: sorted sample times within [0, t_end]");
  let state = assembleInitialState(model);
  let t = 0;
  const samples: WscgSimulationSample[] = [];
  for (const target of times) {
    while (target - t > SAMPLE_EPS_S) {
      const h = Math.min(dt, target - t);
      state = stepState(model, control, t, h, state);
      t += h;
    }
    samples.push(sampleOf(model, control, target, state));
  }
  return { control, dt_s: dt, samples };
}
