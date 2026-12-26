/** Streaming counterpart of the Python RATTLE trajectory measurements (#6559). */
import { totalEnergyJ } from "./fallingChainRattleCore";
import {
  type ChainState,
  type ChainTopology,
  type StepResult,
  type Vec2,
  requireFiniteNumber,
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
  private readonly expected;
  private readonly initialEnergy: number;
  private readonly speed: number;
  private readonly linearScale: number;
  private readonly angularScale: number;
  private readonly energyScale: number;
  private previous: ChainState;
  private supportX = 0;
  private supportY = 0;
  private maxima: BalancePeaks;

  constructor(
    private readonly topology: ChainTopology,
    initial: ChainState,
    private readonly gravityMS2: number,
  ) {
    this.initialEnergy = totalEnergyJ(topology, initial, gravityMS2);
    const length = sum(topology.linkLengthsM);
    const mass = sum(topology.nodeMassesKg);
    const launchWork = totalEnergyJ(topology, initial, 0);
    this.speed = Math.sqrt(Math.max(gravityMS2 * length, 2 * launchWork / mass));
    this.linearScale = requirePositiveFinite("momentum scale", mass * this.speed);
    this.angularScale = requirePositiveFinite("angular scale", this.linearScale * length);
    this.energyScale = requirePositiveFinite("energy scale", this.linearScale * this.speed);
    this.previous = initial;
    this.expected = momentum(topology, initial);
    this.maxima = this.measure(initial);
  }

  private measure(state: ChainState): BalancePeaks {
    const actual = momentum(this.topology, state);
    const gap = Math.hypot(
      actual.horizontal - this.expected.horizontal,
      actual.vertical - this.expected.vertical,
    );
    const energy = totalEnergyJ(this.topology, state, this.gravityMS2);
    const sample = {
      energyResidual: Math.abs(energy - this.initialEnergy) / this.energyScale,
      linearMomentumResidual: gap / this.linearScale,
      angularMomentumResidual: Math.abs(actual.angular - this.expected.angular) / this.angularScale,
      ...linkErrors(this.topology.linkLengthsM, state, this.speed),
    };
    for (const [key, value] of Object.entries(sample)) requireFiniteNumber(key, value);
    return sample;
  }

  /** Consume the actual step duration and the impulses from both constraint kicks. */
  record(step: StepResult, dtS: number): void {
    const dt = requirePositiveFinite("dtS", dtS);
    // Check the entire impulse field before changing any cumulative quantity.
    requireVec2Array("supportImpulseNs", step.supportImpulseNs, this.topology.nodeMassesKg.length);
    this.topology.nodeMassesKg.forEach((mass, index) => {
      const impulse = step.supportImpulseNs[index];
      const before = this.previous.positionsM[index];
      const after = step.state.positionsM[index];
      const gravityImpulse = -mass * this.gravityMS2 * dt;
      this.supportX += impulse[0];
      this.supportY += impulse[1];
      this.expected.horizontal += impulse[0];
      this.expected.vertical += impulse[1] + gravityImpulse;
      // Gravity kicks act at opposite ends of a step. A support's arm is fixed.
      this.expected.angular += cross(before, impulse) + (before[0] + after[0]) * 0.5 * gravityImpulse;
    });
    this.maxima = combinePeaks(this.maxima, this.measure(step.state));
    this.previous = step.state;
  }

  get peaks(): BalancePeaks {
    return this.maxima;
  }

  get supportImpulseNs(): Vec2 {
    return [this.supportX, this.supportY];
  }
}
