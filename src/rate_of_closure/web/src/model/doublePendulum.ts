/** Passive and prescribed-torque double-pendulum integration. */

import { PrescribedTorqueProfile } from "./torqueProfiles";
import { requireTiltMassMatrix } from "./tiltPendulumMassMatrix";
import {
  DOUBLE_PENDULUM_JOINT_IDS,
  DOUBLE_PENDULUM_MODEL_ID,
  JointLockConfig,
  SHOULDER_JOINT_ID,
  WRIST_JOINT_ID,
} from "./jointLocks";
import {
  addLocalizedTorqueOffsets,
  normalizeLocalizedTorqueOffsets,
} from "./localizedTorque";
import {
  PASSIVE_DOUBLE_PENDULUM_RUN,
  type DoublePendulumRunConfig,
} from "./doublePendulumRun";
import { GRAVITY_M_S2, cross, dot, scale, sub, type Vec3 } from "./impactPhysics";

export type { LocalizedTorqueOffsetTs } from "./localizedTorque";
export {
  PASSIVE_DOUBLE_PENDULUM_RUN,
  passiveDoublePendulumRun,
  prescribedDoublePendulumRun,
  summarizeDoublePendulumRun,
  withJointLocks,
  type AppliedTorqueSample,
  type DoublePendulumRunConfig,
  type DoublePendulumRunSummary,
} from "./doublePendulumRun";

export {
  DOUBLE_PENDULUM_JOINT_IDS,
  DOUBLE_PENDULUM_MODEL_ID,
  JointLockConfig,
  NO_JOINT_LOCKS,
  SHOULDER_JOINT_ID,
  WRIST_JOINT_ID,
} from "./jointLocks";

export interface PendulumParams {
  m1: number;
  l1: number;
  lc1: number;
  i1: number;
  m2: number;
  l2: number;
  lc2: number;
  i2: number;
  d1: number;
  d2: number;
}

export type PendulumState = [number, number, number, number];
export type JointTorquesNm = readonly [number, number];

export const DOUBLE_PENDULUM_DT_S = 1e-3;

/** Match the fixed-step count used by the browser/Python reference pipeline. */
export function effectiveDoublePendulumDurationS(durationS: number): number {
  if (!Number.isFinite(durationS) || durationS <= 0) {
    throw new Error("double-pendulum duration must be finite and > 0");
  }
  const steps = Math.round(durationS / DOUBLE_PENDULUM_DT_S);
  if (steps < 1) throw new Error("double-pendulum duration must contain at least one RK4 step");
  return steps * DOUBLE_PENDULUM_DT_S;
}


/** UpstreamDrift golf defaults — same segment formulas as the Rust kernel. */
export function golfDefaultParams(): PendulumParams {
  const m1 = 7.5;
  const l1 = 0.75;
  const lc1 = l1 * 0.45;
  const i1 = (1 / 12) * m1 * l1 * l1 + m1 * lc1 * lc1;
  const l2 = 1;
  const ms = 0.15;
  const mh = 0.2;
  const m2 = ms + mh;
  const shaftCom = l2 * 0.43;
  const lc2 = (shaftCom * ms + l2 * mh) / m2;
  const iShaft = (1 / 12) * ms * l2 * l2;
  const parallel = ms * (shaftCom - lc2) ** 2 + mh * (l2 - lc2) ** 2;
  const i2 = iShaft + parallel + m2 * lc2 * lc2;
  return { m1, l1, lc1, i1, m2, l2, lc2, i2, d1: 0.4, d2: 0.25 };
}

/** In-plane gravity components for the three sequential plane tilts (rad). */
export function inPlaneGravity(
  yaw: number,
  sideTilt: number,
  forwardTilt: number,
  gravity = 9.80665,
): [number, number] {
  void yaw;
  const cosSide = Math.cos(sideTilt);
  return [
    gravity * cosSide * Math.sin(forwardTilt),
    -gravity * cosSide * Math.cos(forwardTilt),
  ];
}

interface PendulumSystem {
  m11: number;
  m12: number;
  m22: number;
  rhs1: number;
  rhs2: number;
}

function pendulumSystem(
  p: PendulumParams,
  state: PendulumState,
  gravity: [number, number],
  torques: JointTorquesNm,
): PendulumSystem {
  const [theta1, theta2, omega1, omega2] = state;
  const cos2 = Math.cos(theta2);
  const m11 = p.i1 + p.i2 + p.m2 * p.l1 ** 2 + 2 * p.m2 * p.l1 * p.lc2 * cos2;
  const m12 = p.i2 + p.m2 * p.l1 * p.lc2 * cos2;
  const m22 = p.i2;
  const h = -p.m2 * p.l1 * p.lc2 * Math.sin(theta2);
  const c1 = h * (2 * omega1 * omega2 + omega2 ** 2);
  const c2 = -h * omega1 ** 2;
  const totalAngle = theta1 + theta2;
  const [gx, gy] = gravity;
  const arm = p.m1 * p.lc1 + p.m2 * p.l1;
  const club = p.m2 * p.lc2;
  const g1 = -arm * (gx * Math.cos(theta1) + gy * Math.sin(theta1))
    - club * (gx * Math.cos(totalAngle) + gy * Math.sin(totalAngle));
  const g2 = -club * (gx * Math.cos(totalAngle) + gy * Math.sin(totalAngle));
  const rhs1 = torques[0] - (c1 + g1 + p.d1 * omega1);
  const rhs2 = torques[1] - (c2 + g2 + p.d2 * omega2);
  return { m11, m12, m22, rhs1, rhs2 };
}

/** Generalized accelerations [alpha1, alpha2] for the planar double pendulum. */
function pendulumAccelerations(
  p: PendulumParams,
  state: PendulumState,
  gravity: [number, number],
  torques: JointTorquesNm,
): [number, number] {
  const { m11, m12, m22, rhs1, rhs2 } = pendulumSystem(
    p,
    state,
    gravity,
    torques,
  );
  const det = m11 * m22 - m12 ** 2;
  return [(m22 * rhs1 - m12 * rhs2) / det, (-m12 * rhs1 + m11 * rhs2) / det];
}

function pendulumDerivatives(
  p: PendulumParams,
  state: PendulumState,
  gravity: [number, number],
  torques: JointTorquesNm,
): PendulumState {
  const [, , omega1, omega2] = state;
  return [
    omega1,
    omega2,
    ...pendulumAccelerations(p, state, gravity, torques),
  ];
}

function lockedPendulumDerivatives(
  params: PendulumParams,
  state: PendulumState,
  gravity: [number, number],
  torques: JointTorquesNm,
  locked: readonly [boolean, boolean],
): PendulumState {
  if (locked[0] && state[2] !== 0) {
    throw new Error("locked shoulder requires zero initial relative velocity");
  }
  if (locked[1] && state[3] !== 0) {
    throw new Error("locked wrist requires zero initial relative velocity");
  }
  if (locked[0] && locked[1]) return [0, 0, 0, 0];
  const system = pendulumSystem(params, state, gravity, torques);
  if (locked[0]) return [0, state[3], 0, system.rhs2 / system.m22];
  return [state[2], 0, system.rhs1 / system.m11, 0];
}

const addScaled = (
  state: PendulumState,
  scale: number,
  slope: PendulumState,
): PendulumState => state.map((value, index) =>
  value + scale * slope[index],
) as PendulumState;

function rk4WithSlope(
  state: PendulumState,
  timeS: number,
  dt: number,
  slope: (timeS: number, state: PendulumState) => PendulumState,
): PendulumState {
  const k1 = slope(timeS, state);
  const k2 = slope(timeS + dt / 2, addScaled(state, dt / 2, k1));
  const k3 = slope(timeS + dt / 2, addScaled(state, dt / 2, k2));
  const k4 = slope(timeS + dt, addScaled(state, dt, k3));
  return state.map((value, index) => value + (dt / 6) * (
    k1[index] + 2 * k2[index] + 2 * k3[index] + k4[index]
  )) as PendulumState;
}

export function pendulumRk4StepForced(
  params: PendulumParams,
  state: PendulumState,
  gravity: [number, number],
  timeS: number,
  dt: number,
  torqueAt: (timeS: number) => JointTorquesNm,
): PendulumState {
  if (!Number.isFinite(timeS) || !Number.isFinite(dt) || dt <= 0) {
    throw new Error("RK4 time and step must be finite with step > 0");
  }
  const slope = (time: number, value: PendulumState): PendulumState => {
    const torque = torqueAt(time);
    if (torque.length !== 2 || torque.some((item) => !Number.isFinite(item))) {
      throw new Error("joint torques must contain two finite values");
    }
    return pendulumDerivatives(params, value, gravity, torque);
  };
  return rk4WithSlope(state, timeS, dt, slope);
}

function pendulumRk4StepLocked(
  params: PendulumParams,
  state: PendulumState,
  gravity: [number, number],
  timeS: number,
  dt: number,
  torqueAt: (timeS: number) => JointTorquesNm,
  locked: readonly [boolean, boolean],
): PendulumState {
  const slope = (time: number, value: PendulumState): PendulumState => {
    const torque = torqueAt(time);
    if (torque.length !== 2 || torque.some((item) => !Number.isFinite(item))) {
      throw new Error("joint torques must contain two finite values");
    }
    return lockedPendulumDerivatives(params, value, gravity, torque, locked);
  };
  const values = rk4WithSlope(state, timeS, dt, slope);
  return [
    locked[0] ? state[0] : values[0],
    locked[1] ? state[1] : values[1],
    locked[0] ? 0 : values[2],
    locked[1] ? 0 : values[3],
  ];
}

export function pendulumRk4Step(
  params: PendulumParams,
  state: PendulumState,
  gravity: [number, number],
  dt: number,
): PendulumState {
  return pendulumRk4StepForced(params, state, gravity, 0, dt, () => [0, 0]);
}

export function simulatePendulum(
  params: PendulumParams,
  initial: PendulumState,
  gravity: [number, number],
  dt: number,
  nSteps: number,
): PendulumState[] {
  const output: PendulumState[] = [initial];
  let current = initial;
  for (let index = 0; index < nSteps; index += 1) {
    current = pendulumRk4Step(params, current, gravity, dt);
    output.push(current);
  }
  return output;
}

function validateProfile(profile: PrescribedTorqueProfile, durationS: number): void {
  if (profile.modelId !== DOUBLE_PENDULUM_MODEL_ID) {
    throw new Error(`profile model_id must be ${DOUBLE_PENDULUM_MODEL_ID}`);
  }
  const actual = new Set(profile.assignments.map((item) => item.jointId));
  if (
    actual.size !== DOUBLE_PENDULUM_JOINT_IDS.length ||
    DOUBLE_PENDULUM_JOINT_IDS.some((jointId) => !actual.has(jointId))
  ) {
    throw new Error("profile joint assignments must contain exactly shoulder and wrist");
  }
  if (profile.timeDomainS[0] > 0 || profile.timeDomainS[1] < durationS) {
    throw new Error("profile time domain must cover the complete simulation run");
  }
}

export function simulateConfiguredPendulum(
  params: PendulumParams,
  initial: PendulumState,
  gravity: [number, number],
  dt: number,
  nSteps: number,
  config: DoublePendulumRunConfig = PASSIVE_DOUBLE_PENDULUM_RUN,
): PendulumState[] {
  if (!(config.jointLocks instanceof JointLockConfig)) {
    throw new Error("jointLocks must be a JointLockConfig");
  }
  const locked = config.jointLocks.mask;
  if (locked[0] && initial[2] !== 0) {
    throw new Error("locked shoulder initial relative velocity must be zero");
  }
  if (locked[1] && initial[3] !== 0) {
    throw new Error("locked wrist initial relative velocity must be zero");
  }
  if (
    config.mode === "passive" &&
    !locked.some(Boolean) &&
    (config.commandedTorqueOffsets?.length ?? 0) === 0
  ) {
    return simulatePendulum(params, initial, gravity, dt, nSteps);
  }
  const durationS = nSteps * dt;
  const torqueOffsets = normalizeLocalizedTorqueOffsets(
    config.commandedTorqueOffsets ?? [], durationS,
  );
  if (config.mode === "prescribed") validateProfile(config.profile, durationS);
  const torqueAt = (timeS: number): JointTorquesNm => {
    const base: JointTorquesNm = config.mode === "passive"
      ? [0, 0]
      : (() => {
          const values = config.profile.evaluate(Math.min(Math.max(timeS, 0), durationS));
          return [values[SHOULDER_JOINT_ID], values[WRIST_JOINT_ID]];
        })();
    return addLocalizedTorqueOffsets(base, torqueOffsets, timeS);
  };
  const output: PendulumState[] = [initial];
  let current = initial;
  for (let index = 0; index < nSteps; index += 1) {
    current = locked.some(Boolean)
      ? pendulumRk4StepLocked(
          params, current, gravity, index * dt, dt, torqueAt, locked,
        )
      : pendulumRk4StepForced(
          params, current, gravity, index * dt, dt, torqueAt,
        );
    output.push(current);
  }
  return output;
}

// --- Tilt-coupled double pendulum + axial roll DOF (Panel th_bba5775c13e7) ---
// App frame x target, y up, z right; swing plane R = Rz(yaw) Rx(side) Ry(fwd).
// In-plane gravity is R^T g (yaw rotates world delivery only); hub acceleration
// r0''(t) enters as -r0''(t). Axial roll is orthogonal to the planar links.
export interface PlaneTilts { readonly yawRad: number; readonly sideTiltRad: number; readonly forwardTiltRad: number; }
export const ZERO_PLANE_TILTS: PlaneTilts = Object.freeze({ yawRad: 0, sideTiltRad: 0, forwardTiltRad: 0 });
export interface TiltCoupledParams extends PendulumParams { readonly rollInertia: number; readonly rollDamping: number; }
/** [theta1, theta2, roll, omega1, omega2, rollRate] in SI units. */
export type TiltCoupledState = [number, number, number, number, number, number];
interface TiltCoupledSimulationOptions {
  tilts?: PlaneTilts; gravity?: number;
  hubAccelerationAt?: (timeS: number) => Vec3;
  torqueAt?: (timeS: number) => readonly [number, number, number];
}
interface PlaneBasis { readonly horizontal: Vec3; readonly normal: Vec3; readonly up: Vec3; }
interface ClubheadWorldState { readonly position: Vec3; readonly velocity: Vec3; readonly speedMps: number; }
type TiltCoupledTorques = readonly [number, number, number];
const ZERO_TILT_TORQUES: TiltCoupledTorques = Object.freeze([0, 0, 0]);

function requireTiltContract(condition: boolean, message: string): void {
  if (!condition) throw new RangeError(message);
}
const finiteTilt = (value: number): boolean => Number.isFinite(value);
function finiteComponents(values: readonly number[], size: number): boolean {
  if (!Array.isArray(values) || values.length !== size) return false;
  // Array.every skips holes, so a missing force could pass as zero.
  for (let i = 0; i < size; i += 1) if (!finiteTilt(values[i])) return false;
  return true;
}
function checkedTiltScalar(value: number, label: string): number {
  requireTiltContract(finiteTilt(value), `${label} must be finite`);
  return value;
}
function validateTilts(tilts: PlaneTilts): void {
  requireTiltContract(finiteTilt(tilts.yawRad), "yawRad must be finite");
  requireTiltContract(finiteTilt(tilts.sideTiltRad), "sideTiltRad must be finite");
  requireTiltContract(finiteTilt(tilts.forwardTiltRad), "forwardTiltRad must be finite");
}
function validateTiltVec3(vector: Vec3, name: string): void {
  requireTiltContract(finiteComponents(vector, 3), `${name} must contain three finite components`);
}
function validateTiltParams(p: TiltCoupledParams): void {
  const positive: Array<[string, number]> = [
    ["m1", p.m1], ["l1", p.l1], ["lc1", p.lc1], ["i1", p.i1],
    ["m2", p.m2], ["l2", p.l2], ["lc2", p.lc2], ["i2", p.i2], ["rollInertia", p.rollInertia],
  ];
  for (const [name, value] of positive) requireTiltContract(finiteTilt(value) && value > 0, `${name} must be finite and > 0`);
  requireTiltContract(p.lc1 <= p.l1, "lc1 must not exceed l1");
  requireTiltContract(p.lc2 <= p.l2, "lc2 must not exceed l2");
  for (const [name, value] of [["d1", p.d1], ["d2", p.d2], ["rollDamping", p.rollDamping]] as Array<[string, number]>) {
    requireTiltContract(finiteTilt(value) && value >= 0, `${name} must be finite and >= 0`);
  }
}
function validateTiltState(state: TiltCoupledState): void {
  requireTiltContract(finiteComponents(state, 6), "state must contain six finite components");
}
function validateTiltTorques(torques: TiltCoupledTorques): void {
  requireTiltContract(finiteComponents(torques, 3), "torques must contain three finite values");
}
function validateTiltGravity(gravity: readonly [number, number]): void {
  requireTiltContract(finiteComponents(gravity, 2), "in-plane gravity must contain two finite components");
}
/** Orthonormal swing-plane basis in the app frame from the three tilts. */
function planeBasis(tilts: PlaneTilts): PlaneBasis {
  validateTilts(tilts);
  const cy = Math.cos(tilts.yawRad), sy = Math.sin(tilts.yawRad);
  const cs = Math.cos(tilts.sideTiltRad), ss = Math.sin(tilts.sideTiltRad);
  const cf = Math.cos(tilts.forwardTiltRad), sf = Math.sin(tilts.forwardTiltRad);
  const horizontal: Vec3 = [cy * cf - sy * ss * sf, -cs * sf, -(sy * cf + cy * ss * sf)];
  const up: Vec3 = [cy * sf + sy * ss * cf, cs * cf, -(sy * sf - cy * ss * cf)];
  return { horizontal, normal: cross(up, horizontal), up };
}

/** Project R^T(g - r0'') into the plane as [horizontal, up] components. */
export function effectiveInPlaneGravity(
  tilts: PlaneTilts,
  hubAcceleration: Vec3 = [0, 0, 0],
  gravity: number = GRAVITY_M_S2,
): [number, number] {
  validateTilts(tilts);
  validateTiltVec3(hubAcceleration, "hub acceleration");
  requireTiltContract(finiteTilt(gravity) && gravity >= 0, "gravity must be finite and >= 0");
  if (hubAcceleration.every((value) => value === 0)) {
    return inPlaneGravity(tilts.yawRad, tilts.sideTiltRad, tilts.forwardTiltRad, gravity);
  }
  // Projecting separately can invent a load in free fall or erase a small transverse one.
  const effective = sub([0, -gravity, 0], hubAcceleration);
  const basis = planeBasis(tilts);
  const project = (axis: Vec3): number => {
    // Project reinforcing vertical terms separately if their difference overflows.
    const component = finiteTilt(effective[1])
      ? dot(effective, axis)
      : -gravity * axis[1] - dot(hubAcceleration, axis);
    if (finiteTilt(component)) return component;
    // A partial dot product can overflow before cancellation. Reserve two bits
    // for the four loads and restore their scale only after the projection.
    const divisor = 4;
    const reduced = sub([0, -gravity / divisor, 0], scale(hubAcceleration, 1 / divisor));
    return dot(reduced, axis) * divisor;
  };
  const projected: [number, number] = [project(basis.horizontal), project(basis.up)];
  validateTiltGravity(projected);
  return projected;
}

/** Derivative [omega1, omega2, rollRate, alpha1, alpha2, alphaRoll]. */
export function tiltCoupledDerivatives(
  params: TiltCoupledParams,
  state: TiltCoupledState,
  gravityInPlane: readonly [number, number],
  torques: TiltCoupledTorques = ZERO_TILT_TORQUES,
): TiltCoupledState {
  validateTiltParams(params);
  validateTiltState(state);
  validateTiltGravity(gravityInPlane);
  validateTiltTorques(torques);
  const [theta1, theta2, , omega1, omega2, rollRate] = state;
  // i1 and i2 already include the parallel-axis terms about each pivot.
  requireTiltMassMatrix(
    params.i1 + params.m2 * params.l1 ** 2,
    params.m2 * params.l1 * params.lc2 * Math.cos(theta2),
    params.i2,
  );
  const planarState: PendulumState = [theta1, theta2, omega1, omega2];
  const [alpha1, alpha2] = pendulumAccelerations(
    params, planarState, [gravityInPlane[0], gravityInPlane[1]],
    [torques[0], torques[1]],
  );
  requireTiltContract(finiteTilt(alpha1) && finiteTilt(alpha2),
    "singular tilt-coupled double-pendulum mass matrix");
  const alphaRoll = (torques[2] - params.rollDamping * rollRate) / params.rollInertia;
  return [omega1, omega2, rollRate, alpha1, alpha2, checkedTiltScalar(alphaRoll, "roll acceleration")];
}

/** Total mechanical energy [J]: planar kinetic + roll kinetic + potential. */
export function tiltCoupledEnergy(
  params: TiltCoupledParams,
  state: TiltCoupledState,
  gravityInPlane: readonly [number, number],
): number {
  validateTiltParams(params);
  validateTiltState(state);
  validateTiltGravity(gravityInPlane);
  const { l1, lc1, lc2, m1, m2 } = params;
  const [theta1, theta2, , omega1, omega2, rollRate] = state;
  const cos2 = Math.cos(theta2);
  const m11 = params.i1 + params.i2 + m2 * l1 ** 2 + 2 * m2 * l1 * lc2 * cos2;
  const m12 = params.i2 + m2 * l1 * lc2 * cos2;
  const planarKinetic = 0.5 * (
    m11 * omega1 ** 2 + 2 * m12 * omega1 * omega2 + params.i2 * omega2 ** 2
  );
  const [gx, gy] = gravityInPlane;
  const e1x = Math.sin(theta1), e1y = -Math.cos(theta1);
  const total = theta1 + theta2;
  const e2x = Math.sin(total), e2y = -Math.cos(total);
  const p1x = lc1 * e1x, p1y = lc1 * e1y;
  const p2x = l1 * e1x + lc2 * e2x, p2y = l1 * e1y + lc2 * e2y;
  const potential = -(m1 * (gx * p1x + gy * p1y) + m2 * (gx * p2x + gy * p2y));
  const energy = planarKinetic + 0.5 * params.rollInertia * rollRate ** 2 + potential;
  return checkedTiltScalar(energy, "mechanical energy");
}

interface TiltForcing {
  readonly gravityAt: (timeS: number) => readonly [number, number];
  readonly torqueAt: (timeS: number) => TiltCoupledTorques;
}
function resolveTiltForcing(options: TiltCoupledSimulationOptions): TiltForcing {
  const tilts = options.tilts ?? ZERO_PLANE_TILTS;
  validateTilts(tilts);
  const gravity = options.gravity ?? GRAVITY_M_S2;
  requireTiltContract(finiteTilt(gravity) && gravity >= 0, "gravity must be finite and >= 0");
  const hubAt = options.hubAccelerationAt ?? (() => [0, 0, 0] as Vec3);
  const torqueAt = options.torqueAt ?? (() => ZERO_TILT_TORQUES);
  return {
    gravityAt: (timeS) => {
      const hubAcceleration = hubAt(timeS);
      validateTiltVec3(hubAcceleration, "hub acceleration");
      return effectiveInPlaneGravity(tilts, hubAcceleration, gravity);
    },
    torqueAt: (timeS) => {
      const torques = torqueAt(timeS);
      validateTiltTorques(torques);
      return torques;
    },
  };
}

const addScaledTilt = (state: TiltCoupledState, scale: number, slope: TiltCoupledState):
  TiltCoupledState => state.map((value, index) =>
    value + scale * slope[index]) as TiltCoupledState;

function rk4TiltStep(
  params: TiltCoupledParams,
  state: TiltCoupledState,
  timeS: number,
  dt: number,
  forcing: TiltForcing,
): TiltCoupledState {
  const endTime = checkedTiltScalar(timeS + dt, "RK4 end time");
  const slope = (time: number, value: TiltCoupledState): TiltCoupledState =>
    tiltCoupledDerivatives(params, value, forcing.gravityAt(time), forcing.torqueAt(time));
  const k1 = slope(timeS, state);
  const k2 = slope(timeS + dt / 2, addScaledTilt(state, dt / 2, k1));
  const k3 = slope(timeS + dt / 2, addScaledTilt(state, dt / 2, k2));
  const k4 = slope(endTime, addScaledTilt(state, dt, k3));
  const next = state.map((value, index) =>
    value + (dt / 6) * (k1[index] + 2 * k2[index] + 2 * k3[index] + k4[index]),
  ) as TiltCoupledState;
  validateTiltState(next);
  return next;
}
function validateTiltStep(dt: number, nSteps: number): void {
  requireTiltContract(finiteTilt(dt) && dt > 0, "dt must be finite and > 0");
  requireTiltContract(Number.isInteger(nSteps) && nSteps >= 0,
    "nSteps must be an integer >= 0");
}

/** One forced RK4 step at simulation time timeS. */
export function tiltCoupledRk4Step(
  params: TiltCoupledParams, state: TiltCoupledState, timeS: number,
  dt: number, options: TiltCoupledSimulationOptions = {},
): TiltCoupledState {
  validateTiltParams(params);
  validateTiltState(state);
  requireTiltContract(finiteTilt(timeS), "timeS must be finite");
  validateTiltStep(dt, 0);
  return rk4TiltStep(params, state, timeS, dt, resolveTiltForcing(options));
}

/** Integrate nSteps fixed RK4 steps of size dt. */
export function simulateTiltCoupledPendulum(
  params: TiltCoupledParams, initial: TiltCoupledState, dt: number,
  nSteps: number, options: TiltCoupledSimulationOptions = {},
): TiltCoupledState[] {
  validateTiltParams(params);
  validateTiltState(initial);
  validateTiltStep(dt, nSteps);
  const forcing = resolveTiltForcing(options);
  const output: TiltCoupledState[] = [initial];
  let current = initial;
  for (let index = 0; index < nSteps; index += 1) {
    current = rk4TiltStep(params, current, index * dt, dt, forcing);
    output.push(current);
  }
  return output;
}

/** Clubhead world position/velocity in the app frame, relative to the hub. */
export function clubheadWorldState(
  params: TiltCoupledParams, state: TiltCoupledState, tilts: PlaneTilts,
): ClubheadWorldState {
  validateTiltParams(params);
  validateTiltState(state);
  const basis = planeBasis(tilts);
  const { l1, l2 } = params;
  const [theta1, theta2, , omega1, omega2] = state;
  const total = theta1 + theta2;
  const x = l1 * Math.sin(theta1) + l2 * Math.sin(total);
  const y = -l1 * Math.cos(theta1) - l2 * Math.cos(total);
  const jointRate = omega1 + omega2;
  const vx = l1 * Math.cos(theta1) * omega1 + l2 * Math.cos(total) * jointRate;
  const vy = l1 * Math.sin(theta1) * omega1 + l2 * Math.sin(total) * jointRate;
  const toWorld = (fx: number, fy: number): Vec3 => [
    basis.horizontal[0] * fx + basis.up[0] * fy,
    basis.horizontal[1] * fx + basis.up[1] * fy,
    basis.horizontal[2] * fx + basis.up[2] * fy,
  ];
  const position = toWorld(x, y);
  const velocity = toWorld(vx, vy);
  validateTiltVec3(position, "clubhead position");
  validateTiltVec3(velocity, "clubhead velocity");
  return { position, velocity, speedMps: checkedTiltScalar(Math.hypot(vx, vy), "clubhead speed") };
}
