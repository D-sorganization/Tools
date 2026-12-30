/** Streaming counterpart of the Python RATTLE trajectory measurements (#6559). */
import { totalEnergyJ } from "./fallingChainRattleCore";
import {
  type ChainState,
  type ChainTopology,
  type StepResult,
  type Vec2,
  requireFiniteNumber,
  requireNonNegativeFinite,
  requirePositiveFinite,
  requireVec2Array,
} from "./fallingChainRattleValidation";

/** Dimensionless maxima over all samples, including the launch. */
export interface BalancePeaks {
  readonly energyResidual: number;
  readonly linearMomentumResidual: number;
  readonly angularMomentumResidual: number;
  readonly maxRelativeLinkDrift: number;
  readonly maxTangencyError: number;
}

/** For matched-work runs, each diagnostic reports the worse of the two meshes. */
export const combinePeaks = (left: BalancePeaks, right: BalancePeaks): BalancePeaks => ({
  energyResidual: Math.max(left.energyResidual, right.energyResidual),
  linearMomentumResidual: Math.max(left.linearMomentumResidual, right.linearMomentumResidual),
  angularMomentumResidual: Math.max(left.angularMomentumResidual, right.angularMomentumResidual),
  maxRelativeLinkDrift: Math.max(left.maxRelativeLinkDrift, right.maxRelativeLinkDrift),
  maxTangencyError: Math.max(left.maxTangencyError, right.maxTangencyError),
});

const sum = (values: readonly number[]) => values.reduce((total, value) => total + value, 0);
const cross = (point: Vec2, vector: Vec2) => point[0] * vector[1] - point[1] * vector[0];

function momentum(topology: ChainTopology, state: ChainState) {
  let horizontal = 0;
  let vertical = 0;
  let angular = 0;
  topology.nodeMassesKg.forEach((mass, index) => {
    const velocity = state.velocitiesMs[index];
    horizontal += mass * velocity[0];
    vertical += mass * velocity[1];
    angular += mass * cross(state.positionsM[index], velocity);
  });
  return { horizontal, vertical, angular };
}

function linkErrors(lengths: readonly number[], state: ChainState, speed: number) {
  const { positionsM, velocitiesMs } = state;
  let maxRelativeLinkDrift = 0;
  let maxTangencyError = 0;
  lengths.forEach((length, index) => {
    const dx = positionsM[index + 1][0] - positionsM[index][0];
    const dy = positionsM[index + 1][1] - positionsM[index][1];
    const dvx = velocitiesMs[index + 1][0] - velocitiesMs[index][0];
    const dvy = velocitiesMs[index + 1][1] - velocitiesMs[index][1];
    const drift = Math.abs(Math.hypot(dx, dy) - length) / length;
    const tangency = Math.abs(dx * dvx + dy * dvy) / length / speed;
    maxRelativeLinkDrift = Math.max(maxRelativeLinkDrift, drift);
    maxTangencyError = Math.max(maxTangencyError, tangency);
  });
  return { maxRelativeLinkDrift, maxTangencyError };
}

/** Track a benchmark with fixed supports and no drive after launch. */
export class ChainBalance {
  private expected: ReturnType<typeof momentum>;
  private readonly launchWork: number;
  private readonly topology: ChainTopology;
  private readonly fixedNodes: ReadonlySet<number>;
  private readonly initialHeights: readonly number[];
  private readonly speed: number;
  private readonly linearScale: number;
  private readonly angularScale: number;
  private readonly energyScale: number;
  private readonly previous: [number, number][];
  private supportX = 0;
  private supportY = 0;
  private maxima: BalancePeaks;

  constructor(
    topology: ChainTopology,
    initial: ChainState,
    private readonly gravityMS2: number,
  ) {
    requireNonNegativeFinite("gravityMS2", gravityMS2);
    // Read each property once, including prototype getters. Validate before
    // copying so a non-array iterable cannot become a valid mesh by coercion.
    const { linkLengthsM, nodeMassesKg, fixedNodeIndices } = topology;
    this.launchWork = totalEnergyJ({ linkLengthsM, nodeMassesKg, fixedNodeIndices }, initial, 0);
    this.topology = {
      linkLengthsM: [...linkLengthsM],
      nodeMassesKg: [...nodeMassesKg],
      fixedNodeIndices: [...fixedNodeIndices],
    };
    this.fixedNodes = new Set(this.topology.fixedNodeIndices);
    this.previous = initial.positionsM.map(([x, y]) => [x, y]);
    this.initialHeights = initial.positionsM.map((point) => point[1]);
    const length = sum(this.topology.linkLengthsM);
    const mass = sum(this.topology.nodeMassesKg);
    this.speed = Math.sqrt(Math.max(gravityMS2 * length, 2 * this.launchWork / mass));
    this.linearScale = requirePositiveFinite("momentum scale", mass * this.speed);
    this.angularScale = requirePositiveFinite("angular scale", this.linearScale * length);
    this.energyScale = requirePositiveFinite("energy scale", this.linearScale * this.speed);
    this.expected = momentum(this.topology, initial);
    this.maxima = this.measure(initial, 0, this.expected);
  }

  private measure(
    state: ChainState, energyChange: number, expected: ReturnType<typeof momentum>,
  ): BalancePeaks {
    const actual = momentum(this.topology, state);
    const gap = Math.hypot(
      actual.horizontal - expected.horizontal,
      actual.vertical - expected.vertical,
    );
    const sample = {
      energyResidual: Math.abs(energyChange) / this.energyScale,
      linearMomentumResidual: gap / this.linearScale,
      angularMomentumResidual: Math.abs(actual.angular - expected.angular) / this.angularScale,
      ...linkErrors(this.topology.linkLengthsM, state, this.speed),
    };
    for (const [key, value] of Object.entries(sample)) requireFiniteNumber(key, value);
    return sample;
  }

  /** Apply both constraint kicks atomically. A rejected sample leaves the ledger unchanged. */
  record(step: StepResult, dtS: number): void {
    const dt = requirePositiveFinite("dtS", dtS);
    // totalEnergyJ validates every position and velocity before any indexing below.
    const kineticChange = totalEnergyJ(this.topology, step.state, 0) - this.launchWork;
    for (const index of this.fixedNodes) {
      const [x, y] = this.previous[index];
      const [nextX, nextY] = step.state.positionsM[index];
      if (nextX !== x || nextY !== y) {
        throw new RangeError(`fixed node ${index} must remain at its anchor`);
      }
    }
    let massHeightChange = 0;
    requireVec2Array("supportImpulseNs", step.supportImpulseNs, this.topology.nodeMassesKg.length);
    const expected = { ...this.expected };
    let supportX = this.supportX;
    let supportY = this.supportY;
    this.topology.nodeMassesKg.forEach((mass, index) => {
      const impulse = step.supportImpulseNs[index];
      // An invented reaction can cancel gravity and pass both momentum checks.
      if (!this.fixedNodes.has(index) && (impulse[0] !== 0 || impulse[1] !== 0)) {
        throw new RangeError(`supportImpulseNs[${index}] must be zero at a free node`);
      }
      const before = this.previous[index];
      const after = step.state.positionsM[index];
      // Subtract heights before summing so a common offset cannot hide drift.
      if (this.gravityMS2 > 0) massHeightChange += mass * (after[1] - this.initialHeights[index]);
      const gravityImpulse = -mass * this.gravityMS2 * dt;
      supportX += impulse[0];
      supportY += impulse[1];
      expected.horizontal += impulse[0];
      expected.vertical += impulse[1] + gravityImpulse;
      // Gravity kicks act at opposite ends of a step. A support's arm is fixed.
      expected.angular += cross(before, impulse) + (before[0] + after[0]) * 0.5 * gravityImpulse;
    });
    // Finite inputs can still overflow during accumulation or normalization.
    requireFiniteNumber("supportImpulseNs[0]", supportX);
    requireFiniteNumber("supportImpulseNs[1]", supportY);
    const energyChange = kineticChange + this.gravityMS2 * massHeightChange;
    const sample = this.measure(step.state, energyChange, expected);
    this.maxima = combinePeaks(this.maxima, sample);
    this.supportX = supportX;
    this.supportY = supportY;
    this.expected = expected;
    step.state.positionsM.forEach(([x, y], index) => {
      this.previous[index][0] = x;
      this.previous[index][1] = y;
    });
  }

  get peaks(): BalancePeaks {
    return this.maxima;
  }

  get supportImpulseNs(): Vec2 {
    return [this.supportX, this.supportY];
  }
}
