/**
 * Canonical Falling-Chain / Whip physics core, browser mirror of
 * `src/shared/python/falling_chain` (issue #6559, panel record `th_2db7a57432f0`).
 *
 * The Python module is canonical; this mirror is driven by the same shared
 * fixture (`__fixtures__/falling_chain_rattle_parity_v1.json`) so geometry,
 * timestep, launch work and the velocity-tangency normalisation are identical.
 *
 * Coordinates are planar Cartesian positions `q_i`; a link of length `d_i`
 * carries the bilateral constraint `C_i = 0.5 * (|q_{i+1} - q_i|^2 - d_i^2) = 0`.
 */

export type Vec2 = readonly [number, number];

export interface ChainTopology {
  readonly linkLengthsM: readonly number[];
  readonly nodeMassesKg: readonly number[];
  readonly fixedNodeIndices: readonly number[];
}

export interface ChainState {
  readonly positionsM: readonly Vec2[];
  readonly velocitiesMs: readonly Vec2[];
}

export interface StepResult {
  readonly state: ChainState;
  readonly linkTensionsN: readonly number[];
  readonly supportImpulseNs: readonly Vec2[];
}

const MAX_NEWTON_ITERATIONS = 60;
const LINK_DEFECT_TOLERANCE = 1e-12;
const SEMICIRCLE_RADIUS_FRACTION = 1 / 20;
const MINIMUM_U_DROP_CHORDS = 8;
const WHIP_PAYLOAD_FRACTION = 0.1;
const LAUNCH_PROFILE_FRACTION = 4;

export const STANDARD_GRAVITY_M_S2 = 9.80665;

export class ConstraintSolverError extends Error {}

const inverseMass = (topology: ChainTopology): number[] => {
  const fixed = new Set(topology.fixedNodeIndices);
  return topology.nodeMassesKg.map((mass, index) => (fixed.has(index) ? 0 : 1 / mass));
};

const isFixed = (topology: ChainTopology): boolean[] => {
  const fixed = new Set(topology.fixedNodeIndices);
  return topology.nodeMassesKg.map((_mass, index) => fixed.has(index));
};

const gaps = (positions: readonly Vec2[]): Vec2[] => {
  const out: Vec2[] = [];
  for (let index = 0; index < positions.length - 1; index += 1) {
    const a = positions[index];
    const b = positions[index + 1];
    out.push([b[0] - a[0], b[1] - a[1]]);
  }
  return out;
};

const norm = (vector: Vec2): number => Math.hypot(vector[0], vector[1]);
const dot = (a: Vec2, b: Vec2): number => a[0] * b[0] + a[1] * b[1];

const solveTridiagonal = (
  lower: readonly number[],
  diagonal: readonly number[],
  upper: readonly number[],
  rhs: readonly number[],
): number[] => {
  const size = diagonal.length;
  const modifiedUpper = new Array<number>(size).fill(0);
  const modifiedRhs = new Array<number>(size).fill(0);
  let pivot = diagonal[0];
  if (pivot === 0) {
    throw new ConstraintSolverError("constraint system is singular");
  }
  modifiedUpper[0] = size > 1 ? upper[0] / pivot : 0;
  modifiedRhs[0] = rhs[0] / pivot;
  for (let index = 1; index < size; index += 1) {
    pivot = diagonal[index] - lower[index - 1] * modifiedUpper[index - 1];
    if (pivot === 0) {
      throw new ConstraintSolverError("constraint system is singular");
    }
    modifiedUpper[index] = index < size - 1 ? upper[index] / pivot : 0;
    modifiedRhs[index] = (rhs[index] - lower[index - 1] * modifiedRhs[index - 1]) / pivot;
  }
  const solution = new Array<number>(size).fill(0);
  solution[size - 1] = modifiedRhs[size - 1];
  for (let index = size - 2; index >= 0; index -= 1) {
    solution[index] = modifiedRhs[index] - modifiedUpper[index] * solution[index + 1];
  }
  return solution;
};

const constraintDefect = (positions: readonly Vec2[], lengths: readonly number[]): number[] =>
  gaps(positions).map(
    (gap, index) => 0.5 * (dot(gap, gap) - lengths[index] * lengths[index]),
  );

const asymmetricConstraintMatrix = (
  leftPositions: readonly Vec2[],
  rightPositions: readonly Vec2[],
  inverses: readonly number[],
): { lower: number[]; diagonal: number[]; upper: number[] } => {
  const leftGap = gaps(leftPositions);
  const rightGap = gaps(rightPositions);
  const diagonal = leftGap.map(
    (vector, index) => (inverses[index] + inverses[index + 1]) * dot(vector, rightGap[index]),
  );
  const lower = leftGap.slice(1).map(
    (vector, index) => -inverses[index + 1] * dot(vector, rightGap[index]),
  );
  const upper = leftGap.slice(0, -1).map(
    (vector, index) => -inverses[index + 1] * dot(vector, rightGap[index + 1]),
  );
  return { lower, diagonal, upper };
};

const constraintMatrix = (
  positions: readonly Vec2[],
  inverses: readonly number[],
): { lower: number[]; diagonal: number[]; upper: number[] } =>
  asymmetricConstraintMatrix(positions, positions, inverses);

const nodalConstraintForces = (
  positions: readonly Vec2[],
  multipliers: readonly number[],
): Vec2[] => {
  const gap = gaps(positions);
  const nodal: Vec2[] = positions.map(() => [0, 0] as Vec2);
  const mutable = nodal as [number, number][];
  gap.forEach((vector, index) => {
    const forceX = multipliers[index] * vector[0];
    const forceY = multipliers[index] * vector[1];
    mutable[index][0] -= forceX;
    mutable[index][1] -= forceY;
    mutable[index + 1][0] += forceX;
    mutable[index + 1][1] += forceY;
  });
  return nodal;
};

const projectPositions = (
  basePositions: readonly Vec2[],
  predictedPositions: readonly Vec2[],
  lengths: readonly number[],
  inverses: readonly number[],
  scaleS: number,
): { positions: Vec2[]; multipliers: number[] } => {
  let projected = predictedPositions.map((point) => [point[0], point[1]] as Vec2);
  const multipliers = new Array<number>(lengths.length).fill(0);
  const squared = lengths.map((length) => length * length);
  for (let iteration = 0; iteration < MAX_NEWTON_ITERATIONS; iteration += 1) {
    const defect = constraintDefect(projected, lengths);
    const converged = defect.every(
      (value, index) => Math.abs(value) <= LINK_DEFECT_TOLERANCE * squared[index],
    );
    if (converged) {
      return { positions: projected, multipliers };
    }
    const matrix = asymmetricConstraintMatrix(projected, basePositions, inverses);
    const increment = solveTridiagonal(
      matrix.lower,
      matrix.diagonal,
      matrix.upper,
      defect.map((value) => value / scaleS),
    );
    increment.forEach((value, index) => {
      multipliers[index] += value;
    });
    const nodal = nodalConstraintForces(basePositions, multipliers);
    projected = predictedPositions.map((point, index) => [
      point[0] - scaleS * inverses[index] * nodal[index][0],
      point[1] - scaleS * inverses[index] * nodal[index][1],
    ] as Vec2) as Vec2[];
  }
  throw new ConstraintSolverError("Newton-SHAKE failed to reach the defect tolerance");
};

const projectVelocities = (
  positions: readonly Vec2[],
  velocities: readonly Vec2[],
  inverses: readonly number[],
): { velocities: Vec2[]; multipliers: number[] } => {
  const gap = gaps(positions);
  const velocityGap = gaps(velocities);
  const matrix = constraintMatrix(positions, inverses);
  if (matrix.diagonal.length === 0) {
    return { velocities: velocities.slice(), multipliers: [] };
  }
  const multipliers = solveTridiagonal(
    matrix.lower,
    matrix.diagonal,
    matrix.upper,
    gap.map((vector, index) => dot(vector, velocityGap[index])),
  );
  const nodal = nodalConstraintForces(positions, multipliers);
  const projected = velocities.map((velocity, index) => [
    velocity[0] - inverses[index] * nodal[index][0],
    velocity[1] - inverses[index] * nodal[index][1],
  ] as Vec2) as Vec2[];
  return { velocities: projected, multipliers };
};

/** Advance a planar bilateral-link chain by one RATTLE step. */
export const rattleStep = (
  topology: ChainTopology,
  state: ChainState,
  dtS: number,
  gravityMS2: number,
): StepResult => {
  if (!(dtS > 0) || !Number.isFinite(dtS)) {
    throw new Error("dtS must be positive and finite");
  }
  const inverses = inverseMass(topology);
  const fixed = isFixed(topology);
  const gravity: Vec2 = [0, -gravityMS2];
  const lengths = topology.linkLengthsM;

  const velocityHalf: Vec2[] = state.velocitiesMs.map((velocity, index) =>
    fixed[index] ? [0, 0] : [velocity[0] + 0.5 * dtS * gravity[0], velocity[1] + 0.5 * dtS * gravity[1]],
  );
  const predicted = state.positionsM.map((point, index) => [
    point[0] + dtS * velocityHalf[index][0],
    point[1] + dtS * velocityHalf[index][1],
  ] as Vec2);

  const positionStage = projectPositions(
    state.positionsM,
    predicted,
    lengths,
    inverses,
    0.5 * dtS * dtS,
  );
  const positionForces = nodalConstraintForces(state.positionsM, positionStage.multipliers);
  const kickedHalf: Vec2[] = velocityHalf.map((velocity, index) =>
    fixed[index]
      ? [0, 0]
      : [
          velocity[0] - 0.5 * dtS * inverses[index] * positionForces[index][0],
          velocity[1] - 0.5 * dtS * inverses[index] * positionForces[index][1],
        ],
  );

  const fullVelocity: Vec2[] = kickedHalf.map((velocity, index) =>
    fixed[index] ? [0, 0] : [velocity[0] + 0.5 * dtS * gravity[0], velocity[1] + 0.5 * dtS * gravity[1]],
  );
  const velocityStage = projectVelocities(positionStage.positions, fullVelocity, inverses);
  const finalVelocity = velocityStage.velocities.map((velocity, index) =>
    fixed[index] ? ([0, 0] as Vec2) : velocity,
  );

  const velocityForces = nodalConstraintForces(positionStage.positions, velocityStage.multipliers);
  const supportImpulse: Vec2[] = positionStage.positions.map((_point, index) => {
    if (!fixed[index]) {
      return [0, 0] as Vec2;
    }
    return [
      0.5 * dtS * positionForces[index][0] + velocityForces[index][0] - topology.nodeMassesKg[index] * gravity[0] * dtS,
      0.5 * dtS * positionForces[index][1] + velocityForces[index][1] - topology.nodeMassesKg[index] * gravity[1] * dtS,
    ];
  });

  const linkTensionsN = gaps(positionStage.positions).map((gap, index) => {
    const signedImpulse = 0.5 * dtS * positionStage.multipliers[index] + velocityStage.multipliers[index];
    return (signedImpulse * norm(gap)) / dtS;
  });

  return {
    state: { positionsM: positionStage.positions, velocitiesMs: finalVelocity },
    linkTensionsN,
    supportImpulseNs: supportImpulse,
  };
};

export const totalEnergyJ = (
  topology: ChainTopology,
  state: ChainState,
  gravityMS2: number,
): number => {
  let kinetic = 0;
  let potential = 0;
  state.velocitiesMs.forEach((velocity, index) => {
    const mass = topology.nodeMassesKg[index];
    kinetic += 0.5 * mass * (velocity[0] * velocity[0] + velocity[1] * velocity[1]);
    potential += mass * gravityMS2 * state.positionsM[index][1];
  });
  return kinetic + potential;
};

export interface SupportedDropParameters {
  readonly timestepS: number;
  readonly chords: number;
  readonly legSegments: number;
  readonly lengthM: number;
  readonly totalMassKg: number;
  readonly gravityMS2: number;
}

export interface SupportedDropResult {
  readonly supportImpulseNormNs: number;
  readonly supportImpulseNs: Vec2;
  readonly durationS: number;
  readonly linkCount: number;
  readonly energyResidual: number;
}

const foldedUTopology = (
  parameters: SupportedDropParameters,
): { topology: ChainTopology; state: ChainState } => {
  const { chords, legSegments, lengthM, totalMassKg } = parameters;
  if (chords < MINIMUM_U_DROP_CHORDS) {
    throw new Error(`chords must be at least ${MINIMUM_U_DROP_CHORDS}`);
  }
  const radius = SEMICIRCLE_RADIUS_FRACTION * lengthM;
  const chordLength = 2 * radius * Math.sin(Math.PI / (2 * chords));
  const legLength = 0.5 * (lengthM - chords * chordLength);
  if (!(legLength > 0)) {
    throw new Error("semicircle leaves no leg length for this chord count");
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
  const nodeMassesKg = positions.map(() => totalMassKg / positions.length);
  return {
    topology: { linkLengthsM, nodeMassesKg, fixedNodeIndices: [0] },
    state: { positionsM: positions, velocitiesMs: positions.map(() => [0, 0] as Vec2) },
  };
};

/** Benchmark 2 mirror: supported folded U-drop support impulse. */
export const runSupportedUDrop = (parameters: SupportedDropParameters): SupportedDropResult => {
  const { topology, state } = foldedUTopology(parameters);
  const steps = Math.max(1, Math.ceil((0.5 * Math.sqrt(parameters.lengthM / parameters.gravityMS2)) / parameters.timestepS));
  const totalMass = topology.nodeMassesKg.reduce((sum, mass) => sum + mass, 0);
  const velocityScale = Math.sqrt(parameters.gravityMS2 * parameters.lengthM);
  let current = state;
  let impulseX = 0;
  let impulseY = 0;
  const initialEnergy = totalEnergyJ(topology, state, parameters.gravityMS2);
  for (let step = 0; step < steps; step += 1) {
    const result = rattleStep(topology, current, parameters.timestepS, parameters.gravityMS2);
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
    durationS: steps * parameters.timestepS,
    linkCount: topology.linkLengthsM.length,
    energyResidual,
  };
};

export interface WhipParameters {
  readonly timestepS: number;
  readonly links: number;
  readonly lengthM: number;
  readonly totalMassKg: number;
  readonly taperRatio: number;
  readonly launchWorkJ: number;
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
  const steps = Math.max(1, Math.ceil(windowS / parameters.timestepS));
  let current = state;
  let peak = norm(state.velocitiesMs[state.velocitiesMs.length - 1]);
  for (let step = 0; step < steps; step += 1) {
    current = rattleStep(topology, current, parameters.timestepS, 0).state;
    peak = Math.max(peak, norm(current.velocitiesMs[current.velocitiesMs.length - 1]));
  }
  return peak;
};

/** Benchmark 3 mirror: matched-work uniform vs tapered whip amplification. */
export const runTaperedWhip = (parameters: WhipParameters): WhipResult => {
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
