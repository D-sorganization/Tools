/**
 * Design-by-Contract types and boundary validators for the Falling-Chain / Whip
 * browser mirror (`src/rate_of_closure/web/src/model/fallingChainRattle.ts`).
 *
 * Mirrors `src/shared/python/falling_chain/_validation.py` and the boundary
 * checks in `ChainTopology`, `RattleSolver`, and `benchmarks.py` (#6559).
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

export interface FreeFallParameters {
  readonly timestepS: number;
  readonly links: number;
  readonly lengthM: number;
  readonly totalMassKg: number;
  readonly gravityMS2: number;
  readonly durationS?: number;
}

export interface SupportedDropParameters {
  readonly timestepS: number;
  readonly chords: number;
  readonly legSegments: number;
  readonly lengthM: number;
  readonly totalMassKg: number;
  readonly gravityMS2: number;
}

export interface WhipParameters {
  readonly timestepS: number;
  readonly links: number;
  readonly lengthM: number;
  readonly totalMassKg: number;
  readonly taperRatio: number;
  readonly launchWorkJ: number;
}

export const STANDARD_GRAVITY_M_S2 = 9.80665;
export const MINIMUM_U_DROP_CHORDS = 8;

/** Require a finite real number (rejects booleans, strings, NaN, and +/-Infinity). */
export const requireFiniteNumber = (name: string, value: unknown): number => {
  if (typeof value !== "number") {
    throw new TypeError(`${name} must be a real number`);
  }
  if (!Number.isFinite(value)) {
    throw new RangeError(`${name} must be finite`);
  }
  return value;
};

/** Require a strictly positive finite real number. */
export const requirePositiveFinite = (name: string, value: unknown): number => {
  const numeric = requireFiniteNumber(name, value);
  if (!(numeric > 0)) {
    throw new RangeError(`${name} must be positive and finite`);
  }
  return numeric;
};

/** Require a non-negative finite real number. */
export const requireNonNegativeFinite = (name: string, value: unknown): number => {
  const numeric = requireFiniteNumber(name, value);
  if (numeric < 0) {
    throw new RangeError(`${name} must be non-negative and finite`);
  }
  return numeric;
};

/** Require an integer >= `minimum` (rejects booleans, non-integers, NaN, Infinity). */
export const requireMinInteger = (
  name: string,
  value: unknown,
  minimum: number,
): number => {
  if (typeof value !== "number") {
    throw new TypeError(`${name} must be an integer`);
  }
  if (!Number.isInteger(value)) {
    throw new RangeError(`${name} must be an integer`);
  }
  if (value < minimum) {
    throw new RangeError(`${name} must be at least ${minimum}`);
  }
  return value;
};

/** Require exactly one finite planar vector per node, including pinned nodes. */
export const requireVec2Array = (
  name: string,
  vectors: unknown,
  expectedLength: number,
): void => {
  if (!Array.isArray(vectors) || vectors.length !== expectedLength) {
    throw new RangeError(`${name} must contain ${expectedLength} planar vectors`);
  }
  for (let index = 0; index < vectors.length; index += 1) {
    const entry = vectors[index];
    if (!Array.isArray(entry) || entry.length !== 2) {
      throw new RangeError(`${name}[${index}] must be a 2-element vector`);
    }
    requireFiniteNumber(`${name}[${index}][0]`, entry[0]);
    requireFiniteNumber(`${name}[${index}][1]`, entry[1]);
  }
};

/** Validate chain link lengths, node masses, and fixed-node constraints. */
export const validateTopology = (topology: ChainTopology): void => {
  if (topology === null || typeof topology !== "object") {
    throw new TypeError("topology must be an object");
  }
  const { linkLengthsM, nodeMassesKg, fixedNodeIndices } = topology;
  if (!Array.isArray(linkLengthsM) || linkLengthsM.length < 1) {
    throw new RangeError("linkLengthsM must hold at least one link");
  }
  for (let index = 0; index < linkLengthsM.length; index += 1) {
    requirePositiveFinite(`linkLengthsM[${index}]`, linkLengthsM[index]);
  }
  const nodeCount = linkLengthsM.length + 1;
  if (!Array.isArray(nodeMassesKg) || nodeMassesKg.length !== nodeCount) {
    throw new RangeError(`nodeMassesKg must contain ${nodeCount} positive masses`);
  }
  for (let index = 0; index < nodeMassesKg.length; index += 1) {
    requirePositiveFinite(`nodeMassesKg[${index}]`, nodeMassesKg[index]);
  }
  if (!Array.isArray(fixedNodeIndices)) {
    throw new TypeError("fixedNodeIndices must be an array");
  }
  const seen = new Set<number>();
  for (let index = 0; index < fixedNodeIndices.length; index += 1) {
    const nodeIndex = requireMinInteger(
      `fixedNodeIndices[${index}]`,
      fixedNodeIndices[index],
      0,
    );
    if (nodeIndex >= nodeCount) {
      throw new RangeError("fixedNodeIndices must index existing nodes");
    }
    if (seen.has(nodeIndex)) {
      throw new RangeError("fixedNodeIndices must be distinct");
    }
    seen.add(nodeIndex);
  }
  for (const nodeIndex of seen) {
    if (seen.has(nodeIndex + 1)) {
      throw new RangeError("fixedNodeIndices cannot join two adjacent fixed nodes");
    }
  }
};

/** Require finite node coordinates and velocities, with every fixed node at rest. */
export const validateState = (topology: ChainTopology, state: ChainState): void => {
  if (state === null || typeof state !== "object") {
    throw new TypeError("state must be an object");
  }
  const nodeCount = topology.nodeMassesKg.length;
  requireVec2Array("positionsM", state.positionsM, nodeCount);
  requireVec2Array("velocitiesMs", state.velocitiesMs, nodeCount);
  for (const index of topology.fixedNodeIndices) {
    const [vx, vy] = state.velocitiesMs[index];
    if (vx !== 0 || vy !== 0) {
      throw new RangeError(`fixed node ${index} must be at rest`);
    }
  }
};

// Match _MAX_DT_S in falling_chain/rattle_chain_model.py before shortening
// the final step. The nominal step is part of the benchmark specification.
const MAX_BENCHMARK_STEP_S = 0.02;
// Match _MAX_GRAVITY_MPS2 in falling_chain/mesh_contract.py. Only the
// gravity-driven benchmarks require strictly positive acceleration.
const MAX_BENCHMARK_GRAVITY_MS2 = 1_000;

function validateBenchmarkGravity(value: unknown): number {
  const gravity = requirePositiveFinite("gravityMS2", value);
  if (gravity > MAX_BENCHMARK_GRAVITY_MS2) {
    throw new RangeError(`gravityMS2 must be at most ${MAX_BENCHMARK_GRAVITY_MS2} m/s²`);
  }
  return gravity;
}

function validateBenchmarkStep(parameters: { readonly timestepS: number }): number {
  if (parameters === null || typeof parameters !== "object" || Array.isArray(parameters)) {
    throw new TypeError("parameters must be an object");
  }
  const step = requirePositiveFinite("timestepS", parameters.timestepS);
  if (step > MAX_BENCHMARK_STEP_S) {
    throw new RangeError(`timestepS must be at most ${MAX_BENCHMARK_STEP_S} seconds`);
  }
  if (!(0.5 * step * step > 0)) {
    throw new RangeError("timestepS must satisfy 0.5 * timestepS^2 > 0");
  }
  return step;
}

/** Validate and return an immutable snapshot for Benchmark 1 (unsupported free fall). */
export const validateFreeFallParameters = (
  parameters: FreeFallParameters,
): FreeFallParameters => {
  const timestepS = validateBenchmarkStep(parameters);
  const links = requireMinInteger("links", parameters.links, 1);
  const lengthM = requirePositiveFinite("lengthM", parameters.lengthM);
  const totalMassKg = requirePositiveFinite("totalMassKg", parameters.totalMassKg);
  const gravityMS2 = validateBenchmarkGravity(parameters.gravityMS2);
  const rawDurationS = parameters.durationS;
  if (rawDurationS === undefined) {
    return Object.freeze({ timestepS, links, lengthM, totalMassKg, gravityMS2 });
  }
  const durationS = requirePositiveFinite("durationS", rawDurationS);
  return Object.freeze({ timestepS, links, lengthM, totalMassKg, gravityMS2, durationS });
};

/** Validate and return an immutable snapshot for Benchmark 2 (supported folded U-drop). */
export const validateSupportedDropParameters = (
  parameters: SupportedDropParameters,
): SupportedDropParameters => {
  const timestepS = validateBenchmarkStep(parameters);
  const chords = requireMinInteger("chords", parameters.chords, MINIMUM_U_DROP_CHORDS);
  const legSegments = requireMinInteger("legSegments", parameters.legSegments, 1);
  const lengthM = requirePositiveFinite("lengthM", parameters.lengthM);
  const totalMassKg = requirePositiveFinite("totalMassKg", parameters.totalMassKg);
  const gravityMS2 = validateBenchmarkGravity(parameters.gravityMS2);
  return Object.freeze({ timestepS, chords, legSegments, lengthM, totalMassKg, gravityMS2 });
};

/** Validate and return an immutable snapshot for Benchmark 3 (matched-work tapered whip). */
export const validateWhipParameters = (parameters: WhipParameters): WhipParameters => {
  const timestepS = validateBenchmarkStep(parameters);
  const links = requireMinInteger("links", parameters.links, 2);
  const lengthM = requirePositiveFinite("lengthM", parameters.lengthM);
  const totalMassKg = requirePositiveFinite("totalMassKg", parameters.totalMassKg);
  const taperRatio = requirePositiveFinite("taperRatio", parameters.taperRatio);
  if (taperRatio < 1) {
    throw new RangeError("taperRatio must be at least 1");
  }
  const launchWorkJ = requirePositiveFinite("launchWorkJ", parameters.launchWorkJ);
  return Object.freeze({ timestepS, links, lengthM, totalMassKg, taperRatio, launchWorkJ });
};
