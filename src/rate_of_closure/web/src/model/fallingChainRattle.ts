/**
 * Canonical Falling-Chain / Whip physics core, browser mirror of
 * `src/shared/python/falling_chain` (issue #6559, panel record `th_2db7a57432f0`).
 *
 * The Python module is canonical; this mirror is driven by the same shared
 * fixture (`__fixtures__/falling_chain_rattle_parity_v1.json`) so geometry,
 * timestep, launch work and the velocity-tangency normalisation are identical.
 */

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

export interface FreeFallResult {
  readonly timestepS: number;
  readonly durationS: number;
  readonly links: number;
  readonly lengthM: number;
  readonly totalMassKg: number;
  readonly gravityMS2: number;
  readonly maxTensionN: number;
  readonly shapeDriftM: number;
  readonly nodeAccelerationSpreadMS2: number;
  readonly energyResidual: number;
}

export interface SupportedDropResult {
  readonly supportImpulseNormNs: number;
  readonly supportImpulseNs: Vec2;
  readonly durationS: number;
  readonly linkCount: number;
  readonly energyResidual: number;
}

export interface WhipResult {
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
  if (!(durationS > 0) || !Number.isFinite(durationS) || durationS > MAX_STEPS * timestepS) {
    throw new RangeError("benchmark duration must be positive and within the step budget");
  }
  const whole = Math.floor(durationS / timestepS);
  const steps = whole + Number(whole * timestepS < durationS);
  for (let index = 1; index < steps; index += 1) yield timestepS;
  yield steps * timestepS === durationS ? timestepS : durationS - (steps - 1) * timestepS;
}

/** Benchmark 1 mirror: unsupported straight chain released from rest in gravity. */
export const runFreeFall = (parameters: FreeFallParameters): FreeFallResult => {
  validateFreeFallParameters(parameters);
  const { timestepS, links, lengthM, totalMassKg, gravityMS2 } = parameters;
  const linkLength = lengthM / links;
  const nodeCount = links + 1;
  const topology: ChainTopology = {
    linkLengthsM: new Array<number>(links).fill(linkLength),
    nodeMassesKg: new Array<number>(nodeCount).fill(totalMassKg / nodeCount),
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
  const durationS = parameters.durationS ?? 0.5 * Math.sqrt(lengthM / gravityMS2);
  const initialEnergy = totalEnergyJ(topology, start, gravityMS2);

  let current = start;
  let maxTensionN = 0;
  for (const dt of benchmarkSteps(durationS, timestepS)) {
    const outcome = rattleStep(topology, current, dt, gravityMS2);
    current = outcome.state;
    outcome.linkTensionsN.forEach((tension) => {
      maxTensionN = Math.max(maxTensionN, Math.abs(tension));
    });
  }

  let shapeDriftM = 0;
  for (let index = 1; index < nodeCount; index += 1) {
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
  const velocityScale = Math.sqrt(gravityMS2 * lengthM);
  const energyResidual =
    Math.abs(totalEnergyJ(topology, current, gravityMS2) - initialEnergy) /
    (totalMassKg * velocityScale * velocityScale);

  return {
    timestepS,
    durationS,
    links,
    lengthM,
    totalMassKg,
    gravityMS2,
    maxTensionN,
    shapeDriftM,
    nodeAccelerationSpreadMS2: Math.max(spreadX, spreadY),
    energyResidual,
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
  // Half-link lumping: each node carries half of each adjacent link, so
  // refining legs or chords independently converges to one uniform chain.
  const totalLinkLength = linkLengthsM.reduce((sum, length) => sum + length, 0);
  const densityKgM = totalMassKg / totalLinkLength;
  const nodeMassesKg = positions.map((_, index) => {
    const left = index > 0 ? linkLengthsM[index - 1] : 0;
    const right = index < linkLengthsM.length ? linkLengthsM[index] : 0;
    return 0.5 * densityKgM * (left + right);
  });
  return {
    topology: { linkLengthsM, nodeMassesKg, fixedNodeIndices: [0] },
    state: { positionsM: positions, velocitiesMs: positions.map(() => [0, 0] as Vec2) },
  };
};

/** Benchmark 2 mirror: supported folded U-drop support impulse. */
export const runSupportedUDrop = (parameters: SupportedDropParameters): SupportedDropResult => {
  validateSupportedDropParameters(parameters);
  const { topology, state } = foldedUTopology(parameters);
  const durationS = 0.5 * Math.sqrt(parameters.lengthM / parameters.gravityMS2);
  const totalMass = topology.nodeMassesKg.reduce((sum, mass) => sum + mass, 0);
  const velocityScale = Math.sqrt(parameters.gravityMS2 * parameters.lengthM);
  let current = state;
  let impulseX = 0;
  let impulseY = 0;
  const initialEnergy = totalEnergyJ(topology, state, parameters.gravityMS2);
  for (const dt of benchmarkSteps(durationS, parameters.timestepS)) {
    const result = rattleStep(topology, current, dt, parameters.gravityMS2);
    current = result.state;
    result.supportImpulseNs.forEach((impulse) => {
      impulseX += impulse[0];
      impulseY += impulse[1];
    });
  }
  const energyResidual =
    Math.abs(totalEnergyJ(topology, current, parameters.gravityMS2) - initialEnergy) /
    (totalMass * velocityScale * velocityScale);
  return {
    supportImpulseNormNs: Math.hypot(impulseX, impulseY),
    supportImpulseNs: [impulseX, impulseY],
    durationS,
    linkCount: topology.linkLengthsM.length,
    energyResidual,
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

const peakTipSpeed = (
  topology: ChainTopology,
  state: ChainState,
  parameters: WhipParameters,
  windowS: number,
): number => {
  let current = state;
  let peak = norm(state.velocitiesMs[state.velocitiesMs.length - 1]);
  for (const dt of benchmarkSteps(windowS, parameters.timestepS)) {
    current = rattleStep(topology, current, dt, 0).state;
    peak = Math.max(peak, norm(current.velocitiesMs[current.velocitiesMs.length - 1]));
  }
  return peak;
};

/** Benchmark 3 mirror: matched-work uniform vs tapered whip amplification. */
export const runTaperedWhip = (parameters: WhipParameters): WhipResult => {
  validateWhipParameters(parameters);
  const uniformTopology = whipTopology(parameters, 1);
  const taperedTopology = whipTopology(parameters, parameters.taperRatio);
  const uniformLaunch = launchState(uniformTopology, parameters);
  const taperedLaunch = launchState(taperedTopology, parameters);
  const velocityScale = Math.sqrt((2 * parameters.launchWorkJ) / parameters.totalMassKg);
  const windowS = (0.5 * parameters.lengthM) / velocityScale;
  const uniformPeakTipSpeedMs = peakTipSpeed(uniformTopology, uniformLaunch.state, parameters, windowS);
  const taperedPeakTipSpeedMs = peakTipSpeed(taperedTopology, taperedLaunch.state, parameters, windowS);
  return {
    launchWorkJ: parameters.launchWorkJ,
    uniformLaunchWorkJ: uniformLaunch.kinetic,
    taperedLaunchWorkJ: taperedLaunch.kinetic,
    uniformPeakTipSpeedMs,
    taperedPeakTipSpeedMs,
    amplificationRatio: taperedPeakTipSpeedMs / uniformPeakTipSpeedMs,
    workRelativeMismatch: Math.abs(uniformLaunch.kinetic - taperedLaunch.kinetic) / parameters.launchWorkJ,
    maxInitialTangencyError: Math.max(
      initialTangencyError(uniformTopology, uniformLaunch.state),
      initialTangencyError(taperedTopology, taperedLaunch.state),
    ),
    windowS,
  };
};
