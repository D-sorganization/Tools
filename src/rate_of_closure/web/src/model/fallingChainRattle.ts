/**
 * Canonical Falling-Chain / Whip physics core, browser mirror of
 * `src/shared/python/falling_chain` (issue #6559, panel record `th_2db7a57432f0`).
 *
 * The Python module is canonical; this mirror is driven by the same shared
 * fixture (`__fixtures__/falling_chain_rattle_parity_v1.json`) so geometry,
 * timestep, launch work and the velocity-tangency normalisation are identical.
 */

import { ChainBalance, combinePeaks, type BalancePeaks } from "./fallingChainBalance";
import {
  ConstraintSolverError,
  dot,
  gaps,
  norm,
  rattleStep,
  totalEnergyJ,
} from "./fallingChainRattleCore";
import {
  type ChainState,
  type ChainTopology,
  type FreeFallParameters,
  type StepResult,
  type SupportedDropParameters,
  type Vec2,
  type WhipParameters,
  MINIMUM_U_DROP_CHORDS,
  STANDARD_GRAVITY_M_S2,
  validateFreeFallParameters,
  validateSupportedDropParameters,
  validateWhipParameters,
} from "./fallingChainRattleValidation";

export {
  ConstraintSolverError,
  STANDARD_GRAVITY_M_S2,
  rattleStep,
  totalEnergyJ,
  type ChainState,
  type ChainTopology,
  type FreeFallParameters,
  type StepResult,
  type SupportedDropParameters,
  type Vec2,
  type WhipParameters,
};

const SEMICIRCLE_RADIUS_FRACTION = 1 / 20;
const WHIP_PAYLOAD_FRACTION = 0.1;
const LAUNCH_PROFILE_FRACTION = 4;

export interface FreeFallResult extends BalancePeaks {
  readonly timestepS: number;
  readonly durationS: number;
  readonly links: number;
  readonly lengthM: number;
  readonly totalMassKg: number;
  readonly gravityMS2: number;
  readonly maxTensionN: number;
  readonly shapeDriftM: number;
  readonly nodeAccelerationSpreadMS2: number;
  /** Maximum norm of v(t)/t minus the gravity vector since release from rest. */
  readonly maxMeanAccelerationErrorMS2: number;
}

export interface SupportedDropResult extends BalancePeaks {
  readonly supportImpulseNormNs: number;
  readonly supportImpulseNs: Vec2;
  readonly durationS: number;
  readonly linkCount: number;
}

export interface WhipResult extends BalancePeaks {
  readonly launchWorkJ: number;
  readonly uniformLaunchWorkJ: number;
  readonly taperedLaunchWorkJ: number;
  readonly uniformPeakTipSpeedMs: number;
  readonly taperedPeakTipSpeedMs: number;
  readonly amplificationRatio: number;
  readonly workRelativeMismatch: number;
  readonly maxInitialTangencyError: number;
  readonly windowS: number;
}

// Match the canonical solver budget and compare grid times directly.
// A rounded quotient alone can create an extra zero-length step.
const MAX_STEPS = 50_000;

function* benchmarkSteps(durationS: number, timestepS: number): Generator<number> {
  if (
    !(durationS > 0) ||
    !Number.isFinite(durationS) ||
    !(timestepS > 0) ||
    !Number.isFinite(timestepS) ||
    durationS > MAX_STEPS * timestepS
  ) {
    throw new RangeError("benchmark duration must be positive and within the step budget");
  }
  const whole = Math.floor(durationS / timestepS);
  const steps = whole + Number(whole * timestepS < durationS);
  if (!Number.isSafeInteger(steps) || steps < 1 || steps > MAX_STEPS) {
    throw new RangeError("benchmark step count must be a safe integer within the step budget");
  }
  const finalStep =
    steps * timestepS === durationS ? timestepS : durationS - (steps - 1) * timestepS;
  if (!(finalStep > 0) || !(0.5 * finalStep * finalStep > 0)) {
    throw new RangeError("benchmark timestep must satisfy 0.5 * dt^2 > 0");
  }
  for (let index = 1; index < steps; index += 1) yield timestepS;
  yield finalStep;
}

/** Each node carries half the mass of each adjacent link, including at a fold. */
function halfLinkMasses(linkLengthsM: readonly number[], totalMassKg: number): number[] {
  const totalLength = linkLengthsM.reduce((sum, length) => sum + length, 0);
  const densityKgM = totalMassKg / totalLength;
  return Array.from({ length: linkLengthsM.length + 1 }, (_, index) => {
    const left = linkLengthsM[index - 1] ?? 0;
    const right = linkLengthsM[index] ?? 0;
    return 0.5 * densityKgM * (left + right);
  });
}

function freeFallLaunch({ links, lengthM, totalMassKg }: FreeFallParameters) {
  const linkLength = lengthM / links;
  const nodeCount = links + 1;
  const linkLengthsM = new Array<number>(links).fill(linkLength);
  const topology: ChainTopology = {
    linkLengthsM,
    nodeMassesKg: halfLinkMasses(linkLengthsM, totalMassKg),
    fixedNodeIndices: [],
  };
  const startPositions: Vec2[] = Array.from(
    { length: nodeCount },
    (_unused, index) => [index * linkLength, 0] as Vec2,
  );
  const start: ChainState = {
    positionsM: startPositions,
    velocitiesMs: startPositions.map(() => [0, 0] as Vec2),
  };
  return { topology, start };
}

function freeFallEndpoint(start: ChainState, current: ChainState, durationS: number) {
  let shapeDriftM = 0;
  for (let index = 1; index < start.positionsM.length; index += 1) {
    const relStartX = start.positionsM[index][0] - start.positionsM[0][0];
    const relStartY = start.positionsM[index][1] - start.positionsM[0][1];
    const relEndX = current.positionsM[index][0] - current.positionsM[0][0];
    const relEndY = current.positionsM[index][1] - current.positionsM[0][1];
    shapeDriftM = Math.max(shapeDriftM, Math.hypot(relEndX - relStartX, relEndY - relStartY));
  }

  const accX = current.velocitiesMs.map((v, i) => (v[0] - start.velocitiesMs[i][0]) / durationS);
  const accY = current.velocitiesMs.map((v, i) => (v[1] - start.velocitiesMs[i][1]) / durationS);
  const spreadX = Math.max(...accX) - Math.min(...accX);
  const spreadY = Math.max(...accY) - Math.min(...accY);
  return { shapeDriftM, nodeAccelerationSpreadMS2: Math.max(spreadX, spreadY) };
}

/** Benchmark 1 mirror: unsupported straight chain released from rest in gravity. */
export const runFreeFall = (parameters: FreeFallParameters): FreeFallResult => {
  const validated = validateFreeFallParameters(parameters);
  const { timestepS, links, lengthM, totalMassKg, gravityMS2 } = validated;
  const { topology, start } = freeFallLaunch(validated);
  const durationS = validated.durationS ?? 0.5 * Math.sqrt(lengthM / gravityMS2);
  const balance = new ChainBalance(topology, start, gravityMS2);

  let current = start;
  let maxTensionN = 0;
  let maxMeanAccelerationErrorMS2 = 0;
  let sample = 0;
  for (const dt of benchmarkSteps(durationS, timestepS)) {
    const outcome = rattleStep(topology, current, dt, gravityMS2);
    balance.record(outcome, dt);
    current = outcome.state;
    // Match the solver clock, including the shortened final step.
    sample += 1;
    const elapsed = Math.min(sample * timestepS, durationS);
    for (const [vx, vy] of current.velocitiesMs) {
      const error = Math.hypot(vx / elapsed, vy / elapsed + gravityMS2);
      maxMeanAccelerationErrorMS2 = Math.max(maxMeanAccelerationErrorMS2, error);
    }
    outcome.linkTensionsN.forEach((tension) => {
      maxTensionN = Math.max(maxTensionN, Math.abs(tension));
    });
  }

  return {
    timestepS,
    durationS,
    links,
    lengthM,
    totalMassKg,
    gravityMS2,
    maxTensionN,
    ...freeFallEndpoint(start, current, durationS),
    maxMeanAccelerationErrorMS2,
    ...balance.peaks,
  };
};

const foldedUTopology = (
  parameters: SupportedDropParameters,
): { topology: ChainTopology; state: ChainState } => {
  const { chords, legSegments, lengthM, totalMassKg } = parameters;
  if (chords < MINIMUM_U_DROP_CHORDS) {
    throw new RangeError(`chords must be at least ${MINIMUM_U_DROP_CHORDS}`);
  }
  const radius = SEMICIRCLE_RADIUS_FRACTION * lengthM;
  const chordLength = 2 * radius * Math.sin(Math.PI / (2 * chords));
  const legLength = 0.5 * (lengthM - chords * chordLength);
  if (!(legLength > 0)) {
    throw new RangeError("semicircle leaves no leg length for this chord count");
  }
  const positions: Vec2[] = [];
  for (let index = 0; index <= legSegments; index += 1) {
    positions.push([0, (-legLength * index) / legSegments]);
  }
  for (let index = 1; index <= chords; index += 1) {
    const angle = Math.PI + (Math.PI * index) / chords;
    positions.push([radius + radius * Math.cos(angle), -legLength + radius * Math.sin(angle)]);
  }
  for (let index = 1; index <= legSegments; index += 1) {
    positions.push([2 * radius, -legLength + (legLength * index) / legSegments]);
  }
  const linkLengthsM = gaps(positions).map((gap) => norm(gap));
  const nodeMassesKg = halfLinkMasses(linkLengthsM, totalMassKg);
  return {
    topology: { linkLengthsM, nodeMassesKg, fixedNodeIndices: [0] },
    state: { positionsM: positions, velocitiesMs: positions.map(() => [0, 0] as Vec2) },
  };
};

/** Benchmark 2 mirror: supported folded U-drop support impulse. */
export const runSupportedUDrop = (parameters: SupportedDropParameters): SupportedDropResult => {
  const validated = validateSupportedDropParameters(parameters);
  const { timestepS, lengthM, gravityMS2 } = validated;
  const { topology, state } = foldedUTopology(validated);
  const durationS = 0.5 * Math.sqrt(lengthM / gravityMS2);
  const balance = new ChainBalance(topology, state, gravityMS2);
  let current = state;
  for (const dt of benchmarkSteps(durationS, timestepS)) {
    const result = rattleStep(topology, current, dt, gravityMS2);
    balance.record(result, dt);
    current = result.state;
  }
  const supportImpulseNs = balance.supportImpulseNs;
  return {
    supportImpulseNormNs: norm(supportImpulseNs),
    supportImpulseNs,
    durationS,
    linkCount: topology.linkLengthsM.length,
    ...balance.peaks,
  };
};

const whipTopology = (parameters: WhipParameters, taperRatio: number): ChainTopology => {
  const { links, lengthM, totalMassKg } = parameters;
  const drivelineMass = (1 - WHIP_PAYLOAD_FRACTION) * totalMassKg;
  const linkLength = lengthM / links;
  const weights: number[] = [];
  for (let index = 0; index < links; index += 1) {
    const midpoint = (index + 0.5) * linkLength;
    const shape = taperRatio === 1 ? 1 : 1 - (1 - 1 / taperRatio) * (midpoint / lengthM);
    weights.push(shape * linkLength);
  }
  const weightSum = weights.reduce((sum, weight) => sum + weight, 0);
  const linkMasses = weights.map((weight) => (drivelineMass * weight) / weightSum);
  const nodeMassesKg = new Array<number>(links + 1).fill(0);
  linkMasses.forEach((mass, index) => {
    nodeMassesKg[index] += 0.5 * mass;
    nodeMassesKg[index + 1] += 0.5 * mass;
  });
  nodeMassesKg[links] += WHIP_PAYLOAD_FRACTION * totalMassKg;
  return { linkLengthsM: new Array<number>(links).fill(linkLength), nodeMassesKg, fixedNodeIndices: [] };
};

const launchState = (
  topology: ChainTopology,
  parameters: WhipParameters,
): { state: ChainState; kinetic: number } => {
  const positions: Vec2[] = [];
  let distance = 0;
  positions.push([0, 0]);
  topology.linkLengthsM.forEach((length) => {
    distance += length;
    positions.push([distance, 0]);
  });
  const profile = positions.map((point) =>
    Math.max(1 - (LAUNCH_PROFILE_FRACTION * point[0]) / parameters.lengthM, 0) ** 2,
  );
  let weight = 0;
  profile.forEach((value, index) => {
    weight += topology.nodeMassesKg[index] * value * value;
  });
  const amplitude = Math.sqrt((2 * parameters.launchWorkJ) / weight);
  const velocitiesMs = profile.map((value) => [0, amplitude * value] as Vec2);
  let kinetic = 0;
  velocitiesMs.forEach((velocity, index) => {
    kinetic += 0.5 * topology.nodeMassesKg[index] * (velocity[0] * velocity[0] + velocity[1] * velocity[1]);
  });
  return { state: { positionsM: positions, velocitiesMs }, kinetic };
};

const initialTangencyError = (topology: ChainTopology, state: ChainState): number => {
  const gap = gaps(state.positionsM);
  const velocityGap = gaps(state.velocitiesMs);
  let worst = 0;
  gap.forEach((vector, index) => {
    worst = Math.max(worst, Math.abs(dot(vector, velocityGap[index])) / topology.linkLengthsM[index]);
  });
  return worst;
};

const measureWhip = (
  topology: ChainTopology,
  state: ChainState,
  timestepS: number,
  windowS: number,
) => {
  const balance = new ChainBalance(topology, state, 0);
  let current = state;
  let peak = norm(state.velocitiesMs[state.velocitiesMs.length - 1]);
  for (const dt of benchmarkSteps(windowS, timestepS)) {
    const step = rattleStep(topology, current, dt, 0);
    balance.record(step, dt);
    current = step.state;
    peak = Math.max(peak, norm(current.velocitiesMs[current.velocitiesMs.length - 1]));
  }
  return { peak, diagnostics: balance.peaks };
};

/** Benchmark 3 mirror: matched-work uniform vs tapered whip amplification. */
export const runTaperedWhip = (parameters: WhipParameters): WhipResult => {
  const validated = validateWhipParameters(parameters);
  const { timestepS, lengthM, totalMassKg, taperRatio, launchWorkJ } = validated;
  const uniformTopology = whipTopology(validated, 1);
  const taperedTopology = whipTopology(validated, taperRatio);
  const uniformLaunch = launchState(uniformTopology, validated);
  const taperedLaunch = launchState(taperedTopology, validated);
  const velocityScale = Math.sqrt((2 * launchWorkJ) / totalMassKg);
  const windowS = (0.5 * lengthM) / velocityScale;
  const uniform = measureWhip(uniformTopology, uniformLaunch.state, timestepS, windowS);
  const tapered = measureWhip(taperedTopology, taperedLaunch.state, timestepS, windowS);
  return {
    launchWorkJ,
    uniformLaunchWorkJ: uniformLaunch.kinetic,
    taperedLaunchWorkJ: taperedLaunch.kinetic,
    ...combinePeaks(uniform.diagnostics, tapered.diagnostics),
    uniformPeakTipSpeedMs: uniform.peak,
    taperedPeakTipSpeedMs: tapered.peak,
    amplificationRatio: tapered.peak / uniform.peak,
    workRelativeMismatch: Math.abs(uniformLaunch.kinetic - taperedLaunch.kinetic) / launchWorkJ,
    maxInitialTangencyError: Math.max(
      initialTangencyError(uniformTopology, uniformLaunch.state),
      initialTangencyError(taperedTopology, taperedLaunch.state),
    ),
    windowS,
  };
};
