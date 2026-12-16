/**
 * Off-Plane Angular Momentum Transfer: Universal-Joint Pendulum Lab (#6407).
 * Equations match AffineDrift `articles/wrist-universal-joint.qmd`.
 */

const DEG_TO_RAD = Math.PI / 180;
const RAD_TO_DEG = 180 / Math.PI;
export const MAX_JOINT_ANGLE_DEG = 85;
export const MAX_INPUT_RATE_RAD_S = 100;

export const UJ_SOURCE_CITATION = Object.freeze({
  title: "The Wrist as a Universal Joint (Numerical Companion & Cardan Analogy)",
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
  readonly axialInertiaRatio: number;
}

export interface UniversalJointTransferResult {
  readonly outputPhaseDeg: number;
  readonly speedRatio: number;
  readonly outputRateRadS: number;
  readonly idealTorqueRatio: number;
  readonly outputTorqueNm: number;
  readonly coplanarMomentumFraction: number;
  readonly offPlaneMomentumFraction: number;
  readonly coplanarEnergyFraction: number;
  readonly energyLossFraction: number;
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
  readonly constraintPowerW: number;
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
  requireFiniteInRange(input.axialInertiaRatio, "axialInertiaRatio", 0, 1);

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
    coplanarMomentumFraction: cosDelta,
    offPlaneMomentumFraction: sinDelta,
    coplanarEnergyFraction: cosDelta * cosDelta,
    energyLossFraction: sinDelta * sinDelta,
  });
}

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
  const sinPsi = Math.sin(psi);
  const cosPsi = Math.cos(psi);

  const pinA: Vec3 = [1, 0, 0];
  const pinB: Vec3 = [0, cosPhi, sinPhi];
  const blockedAxisNc: Vec3 = [0, -sinPhi, cosPhi];
  const axialSpinRadS = input.outerRateRadS * sinPsi;
  const omega: Vec3 = [input.outerRateRadS, input.innerRateRadS * cosPhi, input.innerRateRadS * sinPhi];
  const ncDotOmega = blockedAxisNc[0] * omega[0] + blockedAxisNc[1] * omega[1] + blockedAxisNc[2] * omega[2];
  const lambdaNorm = input.axialInertiaRatio * (
    input.outerRateRadS * input.innerRateRadS * cosPsi -
    sinPhi * sinPsi * input.outerRateRadS * input.outerRateRadS
  );

  return Object.freeze({
    pinA,
    pinB,
    blockedAxisNc,
    axialSpinRadS,
    constraintPowerW: lambdaNorm * ncDotOmega,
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
      jointAngleDeg, inputRateRadS, inputPhaseDeg: phaseDeg, inputTorqueNm: 1, axialInertiaRatio: 0.1,
    });
    points.push({ phaseDeg, speedRatio: res.speedRatio, idealTorqueRatio: res.idealTorqueRatio });
  }
  return points;
}
