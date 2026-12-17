/**
 * Universal-Joint Pendulum Lab (#6407).
 *
 * Cardan kinematics (output phase, speed ratio) and the ideal torque ratio
 * follow AffineDrift `articles/wrist-universal-joint.qmd`. An ideal Cardan
 * coupling is lossless: the ideal torque ratio is the reciprocal of the speed
 * ratio, so transmitted power is conserved. No energy- or momentum-loss
 * fraction is modelled here.
 *
 * The pendulum-triad constraint torque is derived in this module from the
 * torque-free (gravity off) reduced equations of a symmetric body on a gimbal
 * (outer angle phi about pin A, inner angle psi about pin B): phi is cyclic, so
 * p_phi = phi' (I1 cos^2 psi + I3 sin^2 psi) is conserved, and the blocked-axis
 * torque is lambda = I3 (phi'' tan psi + phi' psi').
 */

const DEG_TO_RAD = Math.PI / 180;
const RAD_TO_DEG = 180 / Math.PI;
export const MAX_JOINT_ANGLE_DEG = 85;
export const MAX_INPUT_RATE_RAD_S = 100;

export const UJ_SOURCE_CITATION = Object.freeze({
  title: "Constraint Torques at the Wrist: Grip Geometry, Energy Transfer and Face Control",
  articlePath: "articles/wrist-universal-joint.qmd",
  articleUrl: "https://www.affinedrift.com/articles/wrist-universal-joint.html",
  references: [
    "MathWorks, Driveline Universal Joint (https://www.mathworks.com/help/sdl/ref/universaljoint.html)",
    "Magnus, Kreisel (1971)",
    "Marsden and Ratiu, Introduction to Mechanics and Symmetry (2nd ed., 1999)",
  ],
  trackingRef: "UpstreamDrift#16735",
});

export interface UniversalJointTransferInput {
  readonly jointAngleDeg: number;
  readonly inputRateRadS: number;
  readonly inputPhaseDeg: number;
  readonly inputTorqueNm: number;
}

export interface UniversalJointTransferResult {
  readonly outputPhaseDeg: number;
  readonly speedRatio: number;
  readonly outputRateRadS: number;
  readonly idealTorqueRatio: number;
  readonly outputTorqueNm: number;
}

export interface PendulumTriadInput {
  readonly outerAngleDeg: number;
  readonly innerAngleDeg: number;
  readonly outerRateRadS: number;
  readonly innerRateRadS: number;
  readonly axialInertiaRatio: number;
}

export type Vec3 = readonly [number, number, number];

export interface PendulumTriadResult {
  readonly pinA: Vec3;
  readonly pinB: Vec3;
  readonly blockedAxisNc: Vec3;
  readonly axialSpinRadS: number;
  /** Torque-free outer acceleration phi'' (rad/s^2), gravity off. */
  readonly outerAccelRadS2: number;
  /** Blocked-axis constraint torque lambda / I1 (1/s^2), gravity off. */
  readonly constraintTorqueNorm: number;
  /** Vertical component lambda cos(phi) / I1 of the constraint torque (1/s^2). */
  readonly verticalMomentumRateNorm: number;
}

export interface TransmissionCurvePoint {
  readonly phaseDeg: number;
  readonly speedRatio: number;
  readonly idealTorqueRatio: number;
}

function requireFiniteInRange(value: number, name: string, min: number, max: number): void {
  if (!Number.isFinite(value) || value < min || value > max) {
    throw new RangeError(`${name} must be finite in [${min}, ${max}], got ${value}`);
  }
}

export function computeUniversalJointTransfer(
  input: UniversalJointTransferInput,
): UniversalJointTransferResult {
  requireFiniteInRange(input.jointAngleDeg, "jointAngleDeg", 0, MAX_JOINT_ANGLE_DEG);
  requireFiniteInRange(input.inputRateRadS, "inputRateRadS", 0, MAX_INPUT_RATE_RAD_S);
  requireFiniteInRange(input.inputPhaseDeg, "inputPhaseDeg", -3600, 3600);
  requireFiniteInRange(input.inputTorqueNm, "inputTorqueNm", -1000, 1000);

  const delta = input.jointAngleDeg * DEG_TO_RAD;
  const phi = input.inputPhaseDeg * DEG_TO_RAD;
  const cosDelta = Math.cos(delta);
  const sinDelta = Math.sin(delta);
  const sinPhi = Math.sin(phi);
  const denom = 1 - sinDelta * sinDelta * sinPhi * sinPhi;
  const chi = Math.atan2(cosDelta * sinPhi, Math.cos(phi));
  const speedRatio = cosDelta / denom;
  const idealTorqueRatio = denom / cosDelta;

  return Object.freeze({
    outputPhaseDeg: chi * RAD_TO_DEG,
    speedRatio,
    outputRateRadS: speedRatio * input.inputRateRadS,
    idealTorqueRatio,
    outputTorqueNm: idealTorqueRatio * input.inputTorqueNm,
  });
}

/**
 * Torque-free outer acceleration from d(p_phi)/dt = 0, normalised by I1.
 *
 * Precondition: |psi| < 90 deg and ratio in [0, 1], so the effective inertia
 * cos^2 psi + ratio sin^2 psi is strictly positive.
 */
function torqueFreeOuterAccel(
  psi: number,
  outerRate: number,
  innerRate: number,
  ratio: number,
): number {
  const sinPsi = Math.sin(psi);
  const cosPsi = Math.cos(psi);
  const effectiveInertia = cosPsi * cosPsi + ratio * sinPsi * sinPsi;
  return (2 * (1 - ratio) * sinPsi * cosPsi * innerRate * outerRate) / effectiveInertia;
}

/**
 * Evaluate the gimbal triad and blocked-axis constraint torque (gravity off).
 *
 * Preconditions: angles in [-85, 85] deg, rates in [-100, 100] rad/s,
 * axialInertiaRatio = I3 / I1 in [0, 1]; otherwise RangeError.
 * Postconditions: blockedAxisNc is orthogonal to omega = phi' pinA + psi' pinB
 * (the constraint does no work); constraintTorqueNorm equals
 * I3 d(omega_3)/dt / (I1 cos psi) along the torque-free trajectory.
 */
export function evaluatePendulumTriad(input: PendulumTriadInput): PendulumTriadResult {
  requireFiniteInRange(input.outerAngleDeg, "outerAngleDeg", -85, 85);
  requireFiniteInRange(input.innerAngleDeg, "innerAngleDeg", -85, 85);
  requireFiniteInRange(input.outerRateRadS, "outerRateRadS", -100, 100);
  requireFiniteInRange(input.innerRateRadS, "innerRateRadS", -100, 100);
  requireFiniteInRange(input.axialInertiaRatio, "axialInertiaRatio", 0, 1);

  const phi = input.outerAngleDeg * DEG_TO_RAD;
  const psi = input.innerAngleDeg * DEG_TO_RAD;
  const cosPhi = Math.cos(phi);
  const sinPhi = Math.sin(phi);
  const outerRate = input.outerRateRadS;
  const innerRate = input.innerRateRadS;
  const ratio = input.axialInertiaRatio;

  const outerAccelRadS2 = torqueFreeOuterAccel(psi, outerRate, innerRate, ratio);
  const lambdaNorm = ratio * (outerAccelRadS2 * Math.tan(psi) + outerRate * innerRate);

  return Object.freeze({
    pinA: [1, 0, 0] as Vec3,
    pinB: [0, cosPhi, sinPhi] as Vec3,
    blockedAxisNc: [0, -sinPhi, cosPhi] as Vec3,
    axialSpinRadS: outerRate * Math.sin(psi),
    outerAccelRadS2,
    constraintTorqueNorm: lambdaNorm,
    verticalMomentumRateNorm: lambdaNorm * cosPhi,
  });
}

export function sweepTransmissionCurve(
  jointAngleDeg: number,
  inputRateRadS: number,
  steps = 36,
): readonly TransmissionCurvePoint[] {
  requireFiniteInRange(jointAngleDeg, "jointAngleDeg", 0, MAX_JOINT_ANGLE_DEG);
  requireFiniteInRange(inputRateRadS, "inputRateRadS", 0, MAX_INPUT_RATE_RAD_S);
  if (!Number.isInteger(steps) || steps < 4 || steps > 360) {
    throw new RangeError(`steps must be an integer in [4, 360], got ${steps}`);
  }
  const points: TransmissionCurvePoint[] = [];
  for (let i = 0; i <= steps; i += 1) {
    const phaseDeg = (360 * i) / steps;
    const res = computeUniversalJointTransfer({
      jointAngleDeg, inputRateRadS, inputPhaseDeg: phaseDeg, inputTorqueNm: 1,
    });
    points.push({ phaseDeg, speedRatio: res.speedRatio, idealTorqueRatio: res.idealTorqueRatio });
  }
  return points;
}
