/**
 * Planar bilateral-link symplectic RATTLE core (browser mirror of
 * `src/shared/python/falling_chain/rattle_chain_model.py`, issue #6559).
 *
 * Coordinates are planar Cartesian positions `q_i`; a link of length `d_i`
 * carries the bilateral constraint `C_i = 0.5 * (|q_{i+1} - q_i|^2 - d_i^2) = 0`.
 */

import { binaryUnits, roundedProduct } from "./compensatedGeometry";
import {
  type ChainState,
  type ChainTopology,
  type StepResult,
  type Vec2,
  requireFiniteNumber,
  requireNonNegativeFinite,
  requirePositiveFinite,
  requireVec2Array,
  validateState,
  validateTopology,
} from "./fallingChainRattleValidation";

const MIN_NORMAL = 2 ** -1022; // Smallest normal binary64 value.
const MAX_NEWTON_ITERATIONS = 60;
const LINK_DEFECT_TOLERANCE = 1e-12;
// ChainMesh admits initial drift and scaled Jv independently of Newton convergence.
const DRIFT_TOLERANCE = 1e-10;
const TANGENCY_TOLERANCE = 1e-10;

export class ConstraintSolverError extends Error {}

export const gaps = (positions: readonly Vec2[]): Vec2[] => {
  const out: Vec2[] = [];
  for (let index = 0; index < positions.length - 1; index += 1) {
    const a = positions[index];
    const b = positions[index + 1];
    out.push([b[0] - a[0], b[1] - a[1]]);
  }
  return out;
};

export const norm = (vector: Vec2): number => Math.hypot(vector[0], vector[1]);
export const dot = (a: Vec2, b: Vec2): number => a[0] * b[0] + a[1] * b[1];

const inverseMass = (topology: ChainTopology): number[] => {
  const fixed = new Set(topology.fixedNodeIndices);
  return topology.nodeMassesKg.map((mass, index) => (fixed.has(index) ? 0 : 1 / mass));
};

const isFixed = (topology: ChainTopology): boolean[] => {
  const fixed = new Set(topology.fixedNodeIndices);
  return topology.nodeMassesKg.map((_mass, index) => fixed.has(index));
};

function validatePivot(pivot: number): void {
  // An infinite pivot can silently turn a nonzero correction into zero.
  if (!Number.isFinite(pivot)) {
    throw new ConstraintSolverError("constraint pivot must be finite");
  }
  if (pivot === 0) {
    throw new ConstraintSolverError("constraint system is singular");
  }
}

const fixedLink = (inverses: readonly number[], index: number): boolean =>
  inverses[index] === 0 && inverses[index + 1] === 0;

function solveConstraints(
  matrix: ReturnType<typeof asymmetricConstraintMatrix>,
  rhs: number[],
  inverses: readonly number[],
): number[] {
  // A link between two anchors has no free coordinate. Its off-diagonals
  // already vanish with inverse mass. Match Python's zero multiplier in
  // both kicks, leaving the support reactions to carry the load.
  matrix.diagonal.forEach((_, index) => {
    if (fixedLink(inverses, index)) {
      matrix.diagonal[index] = 1;
      rhs[index] = 0;
    }
  });
  const { lower, diagonal, upper } = matrix;
  const size = diagonal.length;
  const modifiedUpper = new Array<number>(size).fill(0);
  const modifiedRhs = new Array<number>(size).fill(0);
  let pivot = diagonal[0];
  validatePivot(pivot);
  modifiedUpper[0] = size > 1 ? upper[0] / pivot : 0;
  modifiedRhs[0] = rhs[0] / pivot;
  for (let index = 1; index < size; index += 1) {
    pivot = diagonal[index] - lower[index - 1] * modifiedUpper[index - 1];
    validatePivot(pivot);
    modifiedUpper[index] = index < size - 1 ? upper[index] / pivot : 0;
    modifiedRhs[index] = (rhs[index] - lower[index - 1] * modifiedRhs[index - 1]) / pivot;
  }
  const solution = new Array<number>(size).fill(0);
  solution[size - 1] = modifiedRhs[size - 1];
  for (let index = size - 2; index >= 0; index -= 1) {
    solution[index] = modifiedRhs[index] - modifiedUpper[index] * solution[index + 1];
  }
  return solution;
}

const squaredLengthDefect = (positions: readonly Vec2[], lengths: readonly number[]): number[] =>
  gaps(positions).map(
    (gap, index) => dot(gap, gap) - lengths[index] * lengths[index],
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

function characteristicSpeed(
  lengths: readonly number[],
  masses: readonly number[],
  velocities: readonly Vec2[],
  gravity: number,
): number {
  // Python zeros the inverse mass of a pin, but includes its mass in Vc.
  const mass = requireFiniteNumber(
    "total mass", masses.reduce((sum, value) => sum + value, 0),
  );
  const length = requireFiniteNumber(
    "total length", lengths.reduce((sum, value) => sum + value, 0),
  );
  const kinetic = kineticEnergy(masses, velocities);
  if (kinetic === 0 && velocities.some(([vx, vy]) => vx !== 0 || vy !== 0)) {
    throw new RangeError("nonzero motion lost in kinetic energy");
  }
  // Double first when safe: dividing a subnormal energy first can erase it.
  const kineticScale = kinetic > Number.MAX_VALUE / 2 ? 2 * (kinetic / mass) : 2 * kinetic / mass;
  const speed = Math.sqrt(Math.max(gravity === 0 ? 0 : gravity * length, kineticScale));
  if (speed === 0 && (gravity > 0 || kinetic > 0)) {
    throw new RangeError("unrepresentable characteristic speed");
  }
  return requireFiniteNumber("characteristic speed", speed);
}

// Projection would otherwise silently repair a stretched link or erase a radial launch.
function checkInitialLinks(topology: ChainTopology, state: ChainState, gravity: number) {
  const lengths = [...topology.linkLengthsM];
  const speed = characteristicSpeed(lengths, topology.nodeMassesKg, state.velocitiesMs, gravity);
  const chords = gaps(state.positionsM);
  const relative = gaps(state.velocitiesMs);
  const tolerances = lengths.map((length, index) => {
    const tolerance = requirePositiveFinite(
      "squared-length tolerance", LINK_DEFECT_TOLERANCE * (length * length),
    );
    const chordLength = requireFiniteNumber("link chord length", norm(chords[index]));
    if (Math.abs(chordLength - length) > DRIFT_TOLERANCE * length) {
      throw new RangeError("initial positions violate link lengths");
    }
    const defect = requireFiniteNumber("link tangency", dot(chords[index], relative[index]));
    const tangencyTolerance = requireFiniteNumber(
      "tangency tolerance", TANGENCY_TOLERANCE * length * speed,
    );
    if (Math.abs(defect) > tangencyTolerance) {
      throw new RangeError("initial velocities violate link tangency (Jv = 0)");
    }
    return tolerance;
  });
  return { lengths, tolerances };
}

const projectPositions = (
  basePositions: readonly Vec2[],
  predictedPositions: readonly Vec2[],
  { lengths, tolerances }: ReturnType<typeof checkInitialLinks>,
  inverses: readonly number[],
  scaleS: number,
): { positions: Vec2[]; multipliers: number[] } => {
  let projected = predictedPositions.map((point) => [point[0], point[1]] as Vec2);
  const multipliers = new Array<number>(lengths.length).fill(0);
  for (let iteration = 0; iteration < MAX_NEWTON_ITERATIONS; iteration += 1) {
    const defect = squaredLengthDefect(projected, lengths);
    // A fixed span cannot be corrected. Test 2C before halving for Newton:
    // at subnormal scales the half-defect can lose a bit.
    const converged = defect.every((value, index) => Math.abs(value) <= tolerances[index]);
    if (converged) {
      return { positions: projected, multipliers };
    }
    if (iteration === 0 && defect.some((value, index) =>
      fixedLink(inverses, index) && Math.abs(value) > tolerances[index],
    )) {
      throw new ConstraintSolverError("a link between two fixed nodes cannot close");
    }
    const matrix = asymmetricConstraintMatrix(projected, basePositions, inverses);
    const increment = solveConstraints(
      matrix, defect.map((value) => (0.5 * value) / scaleS), inverses,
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
  const matrix = asymmetricConstraintMatrix(positions, positions, inverses);
  const multipliers = solveConstraints(
    matrix, gap.map((vector, index) => dot(vector, velocityGap[index])), inverses,
  );
  const nodal = nodalConstraintForces(positions, multipliers);
  const projected = velocities.map((velocity, index) => [
    velocity[0] - inverses[index] * nodal[index][0],
    velocity[1] - inverses[index] * nodal[index][1],
  ] as Vec2) as Vec2[];
  return { velocities: projected, multipliers };
};

const recoverSupportImpulse = (
  topology: ChainTopology,
  fixed: readonly boolean[],
  positionForces: readonly Vec2[],
  velocityForces: readonly Vec2[],
  gravity: Vec2,
  dtS: number,
): Vec2[] =>
  topology.nodeMassesKg.map((mass, index) => {
    if (!fixed[index]) {
      return [0, 0] as Vec2;
    }
    return [
      0.5 * dtS * positionForces[index][0] + velocityForces[index][0] - mass * gravity[0] * dtS,
      0.5 * dtS * positionForces[index][1] + velocityForces[index][1] - mass * gravity[1] * dtS,
    ];
  });

function predictPositions(
  state: ChainState, fixed: readonly boolean[], dt: number, gravity: number,
): Vec2[] {
  const halfDtSquared = 0.5 * dt * dt;
  const halfKick = 0.5 * dt * gravity;
  const fall = -halfDtSquared * gravity;
  return state.positionsM.map((point, index) => {
    if (fixed[index]) return point;
    const velocity = state.velocitiesMs[index];
    const x = point[0] + dt * velocity[0];
    // Comparable terms can cancel, exposing the rounding of either product.
    if (gravity > 0 && (halfDtSquared < MIN_NORMAL ||
        (velocity[1] >= halfKick / 2 && velocity[1] <= 2 * halfKick))) {
      const unit = binaryUnits(1);
      const rate = binaryUnits(velocity[1]) * unit - binaryUnits(dt / 2) * binaryUnits(gravity);
      const height = binaryUnits(point[1]) * unit * unit + binaryUnits(dt) * rate;
      return [x, roundedProduct(height, 3, "vertical position")];
    }
    const drift = dt * velocity[1];
    // TwoSum preserves the low part when the displacement cancels the height.
    const displacement = drift + fall;
    const roundedFall = displacement - drift;
    const error = (drift - (displacement - roundedFall)) + (fall - roundedFall);
    return [x, (point[1] + displacement) + error];
  });
}

function predictVelocities(
  velocities: readonly Vec2[],
  positionForces: readonly Vec2[],
  inverses: readonly number[],
  { dt, verticalAcceleration }: { dt: number; verticalAcceleration: number },
): Vec2[] {
  // Both gravity kicks have the same acceleration. Apply their sum once
  // with the first constraint kick, before the velocity projection.
  return velocities.map((velocity, index) => {
    if (inverses[index] === 0) return [0, 0];
    const halfInverse = 0.5 * inverses[index];
    const force = positionForces[index];
    return [
      velocity[0] - dt * (halfInverse * force[0]),
      velocity[1] + dt * (verticalAcceleration - halfInverse * force[1]),
    ];
  });
}

/** Advance one RATTLE step from a length-consistent, tangent chain state.
 * Reject incompatible inputs before either constraint kick changes the motion.
 */
export const rattleStep = (
  topology: ChainTopology,
  state: ChainState,
  dtS: number,
  gravityMS2: number,
): StepResult => {
  validateTopology(topology);
  validateState(topology, state);
  const dt = requirePositiveFinite("dtS", dtS);
  const gravityMag = requireNonNegativeFinite("gravityMS2", gravityMS2);

  const links = checkInitialLinks(topology, state, gravityMag);
  const inverses = inverseMass(topology);
  const fixed = isFixed(topology);
  const gravity: Vec2 = [0, -gravityMag];

  const halfDtSquared = requirePositiveFinite("0.5 * dtS²", 0.5 * dt * dt);
  const predicted = predictPositions(state, fixed, dt, gravityMag);
  const positionStage = projectPositions(
    state.positionsM, predicted, links, inverses, halfDtSquared,
  );
  const positionForces = nodalConstraintForces(state.positionsM, positionStage.multipliers);
  const fullVelocity = predictVelocities(
    state.velocitiesMs, positionForces, inverses, { dt, verticalAcceleration: gravity[1] },
  );
  const velocityStage = projectVelocities(positionStage.positions, fullVelocity, inverses);
  const finalVelocity = velocityStage.velocities.map((velocity, index) =>
    fixed[index] ? ([0, 0] as Vec2) : velocity,
  );

  const velocityForces = nodalConstraintForces(positionStage.positions, velocityStage.multipliers);
  const supportImpulseNs = recoverSupportImpulse(
    topology, fixed, positionForces, velocityForces, gravity, dt,
  );
  // The panel defines tension as d_i times the mean multiplier, even when
  // the accepted SHAKE positions retain a small squared-length defect.
  const linkTensionsN = links.lengths.map((length, index) => {
    const signedImpulse = 0.5 * dt * positionStage.multipliers[index] + velocityStage.multipliers[index];
    return (signedImpulse * length) / dt;
  });

  // Direct step consumers need the same finite-output guarantee as a trajectory.
  const next = { positionsM: positionStage.positions, velocitiesMs: finalVelocity };
  validateState(topology, next);
  requireVec2Array("supportImpulseNs", supportImpulseNs, topology.nodeMassesKg.length);
  for (const tension of linkTensionsN) requireFiniteNumber("linkTensionsN", tension);
  return { state: next, linkTensionsN, supportImpulseNs };
};

function kineticEnergy(masses: readonly number[], velocities: readonly Vec2[]): number {
  // Match ChainMesh: halving each node first can erase all of a small launch.
  // Fall back to the half-mass form when only the doubled sum overflows.
  const weightedSum = (factor: number) => velocities.reduce((sum, velocity, index) =>
    sum + factor * masses[index] * dot(velocity, velocity), 0);
  const twiceKinetic = weightedSum(1);
  return Number.isFinite(twiceKinetic) ? twiceKinetic / 2 : weightedSum(0.5);
}

/** Compute total kinetic + gravitational potential energy for `state`. */
export const totalEnergyJ = (
  topology: ChainTopology,
  state: ChainState,
  gravityMS2: number,
): number => {
  validateTopology(topology);
  validateState(topology, state);
  const gravityMag = requireNonNegativeFinite("gravityMS2", gravityMS2);
  const kinetic = kineticEnergy(topology.nodeMassesKg, state.velocitiesMs);
  let potential = 0;
  state.positionsM.forEach((point, index) => {
    potential += topology.nodeMassesKg[index] * gravityMag * point[1];
  });
  return kinetic + potential;
};
