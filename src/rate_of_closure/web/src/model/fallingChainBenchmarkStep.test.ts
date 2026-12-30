import { describe, expect, it } from "vitest";

import { runFreeFall, runSupportedUDrop, runTaperedWhip } from "./fallingChainRattle";
import {
  type FreeFallParameters,
  validateFreeFallParameters,
  validateSupportedDropParameters,
  validateWhipParameters,
} from "./fallingChainRattleValidation";

// Binary64 spacing in the binade containing Python's 0.02 s nominal step cap.
const limit = 0.02;
const spacing = 2 ** -58;
const mesh = { lengthM: 1, totalMassKg: 1, links: 2 };
const drop = { ...mesh, gravityMS2: 1, chords: 8, legSegments: 3 };
const whip = { ...mesh, launchWorkJ: 0.5, taperRatio: 10 };
const fall = { ...mesh, gravityMS2: 1, durationS: 1 / 128 };

describe("canonical benchmark timestep domain", () => {
  it.each([limit - spacing, limit])("accepts a nominal step of %s s", (timestepS) => {
    validateFreeFallParameters({ ...fall, timestepS });
    validateSupportedDropParameters({ ...drop, timestepS });
    validateWhipParameters({ ...whip, timestepS });
    const result = runFreeFall({ ...fall, timestepS });
    expect(result.durationS).toBe(fall.durationS);
    expect(result.timestepS).toBe(timestepS);
    expect(result.energyResidual).toBe(0);
    expect(result.linearMomentumResidual).toBe(0);
  });

  it("rejects an excessive nominal step even if the only step is shortened", () => {
    expect(() => runFreeFall({ ...fall, timestepS: limit + spacing })).toThrow(/timestepS/);
  });

  it("rejects the next larger step before solving the U-drop", () => {
    expect(() => runSupportedUDrop({ ...drop, timestepS: limit + spacing })).toThrow(/timestepS/);
  });

  it("rejects the next larger step before either whip launch", () => {
    expect(() => runTaperedWhip({ ...whip, timestepS: limit + spacing })).toThrow(/timestepS/);
  });
});

// A settings object can expose a live getter. All runs, including both whip
// meshes, must use the same step that passed the canonical domain check.
function liveStep<T extends object>(mesh: T) {
  let reads = 0;
  return {
    ...mesh,
    get timestepS() {
      reads += 1;
      return reads === 1 ? 1 / 128 : 1 / 32;
    },
  };
}

describe("validated step is stable across a benchmark", () => {
  it("reports the original free-fall timestep", () => {
    expect(runFreeFall(liveStep(fall))).toEqual(runFreeFall({ ...fall, timestepS: 1 / 128 }));
  });

  it("integrates the U-drop on the validated grid", () => {
    expect(runSupportedUDrop(liveStep(drop))).toEqual(runSupportedUDrop({ ...drop, timestepS: 1 / 128 }));
  });

  it("uses the validated step for both matched-work meshes", () => {
    expect(runTaperedWhip(liveStep(whip))).toEqual(runTaperedWhip({ ...whip, timestepS: 1 / 128 }));
  });
});

function liveField<T extends object, K extends keyof T>(
  base: T,
  key: K,
  first: T[K],
  second: T[K],
): { params: T; reads: () => number } {
  let count = 0;
  const params = { ...base };
  Object.defineProperty(params, key, {
    enumerable: true,
    get() {
      count += 1;
      return count === 1 ? first : second;
    },
  });
  return { params, reads: () => count };
}

describe("validated parameter snapshots prevent TOCTOU across all fields", () => {
  it("returns frozen snapshots from all benchmark parameter validators", () => {
    const fallInput = { ...fall, timestepS: 1 / 128 };
    const dropInput = {
      chords: drop.chords,
      legSegments: drop.legSegments,
      lengthM: drop.lengthM,
      totalMassKg: drop.totalMassKg,
      gravityMS2: drop.gravityMS2,
      timestepS: 1 / 128,
    };
    const whipInput = { ...whip, timestepS: 1 / 128 };
    const fallSnap = validateFreeFallParameters(fallInput);
    const dropSnap = validateSupportedDropParameters(dropInput);
    const whipSnap = validateWhipParameters(whipInput);
    expect(fallSnap).toEqual(fallInput);
    expect(dropSnap).toEqual(dropInput);
    expect(whipSnap).toEqual(whipInput);
    expect(Object.isFrozen(fallSnap)).toBe(true);
    expect(Object.isFrozen(dropSnap)).toBe(true);
    expect(Object.isFrozen(whipSnap)).toBe(true);
  });

  it.each([
    ["links", 2, 0],
    ["lengthM", 1, Number.NaN],
    ["totalMassKg", 1, -1],
    ["gravityMS2", 1, Number.POSITIVE_INFINITY],
    ["durationS", 1 / 128, Number.NaN],
  ] as const)("snapshots free-fall %s on a single read", (key, first, second) => {
    const base = { ...fall, timestepS: 1 / 128 };
    const { params, reads } = liveField(base, key, first, second);
    expect(runFreeFall(params)).toEqual(runFreeFall(base));
    expect(reads()).toBe(1);
  });

  it("reads optional free-fall durationS once even when undefined", () => {
    const base: FreeFallParameters = { ...mesh, gravityMS2: 1, timestepS: 1 / 128 };
    const { params, reads } = liveField(base, "durationS", undefined, Number.NaN);
    expect(runFreeFall(params)).toEqual(runFreeFall(base));
    expect(reads()).toBe(1);
  });

  it.each([
    ["chords", 8, 0],
    ["legSegments", 3, 0],
    ["lengthM", 1, Number.NaN],
    ["totalMassKg", 1, -1],
    ["gravityMS2", 1, Number.POSITIVE_INFINITY],
  ] as const)("snapshots U-drop %s on a single read", (key, first, second) => {
    const base = { ...drop, timestepS: 1 / 128 };
    const { params, reads } = liveField(base, key, first, second);
    expect(runSupportedUDrop(params)).toEqual(runSupportedUDrop(base));
    expect(reads()).toBe(1);
  });

  it.each([
    ["links", 2, 0],
    ["lengthM", 1, Number.NaN],
    ["totalMassKg", 1, -1],
    ["taperRatio", 10, 0.25],
    ["launchWorkJ", 0.5, 0],
  ] as const)("snapshots tapered-whip %s on a single read", (key, first, second) => {
    const base = { ...whip, timestepS: 1 / 128 };
    const { params, reads } = liveField(base, key, first, second);
    expect(runTaperedWhip(params)).toEqual(runTaperedWhip(base));
    expect(reads()).toBe(1);
  });
});

describe("subnormal timestep underflow and step-count guards", () => {
  it.each([Number.MIN_VALUE, 2 ** -600, 2 ** -537])(
    "rejects timestepS=%s whose half-step squared underflows to zero",
    (timestepS) => {
      expect(() => validateFreeFallParameters({ ...fall, timestepS })).toThrow(RangeError);
      expect(() => validateSupportedDropParameters({ ...drop, timestepS })).toThrow(RangeError);
      expect(() => validateWhipParameters({ ...whip, timestepS })).toThrow(RangeError);
      expect(() => runFreeFall({ ...fall, timestepS })).toThrow(RangeError);
      expect(() => runSupportedUDrop({ ...drop, timestepS })).toThrow(RangeError);
      expect(() => runTaperedWhip({ ...whip, timestepS })).toThrow(RangeError);
    },
  );

  it("rejects tiny representable steps that exceed the benchmark step budget", () => {
    const smallestSquaredStep = 2 ** -536;
    expect(0.5 * smallestSquaredStep * smallestSquaredStep).toBeGreaterThan(0);
    expect(() => validateFreeFallParameters({ ...fall, timestepS: smallestSquaredStep })).not.toThrow();
    expect(() => runFreeFall({ ...fall, timestepS: smallestSquaredStep })).toThrow(RangeError);
    expect(() => runFreeFall({ ...fall, timestepS: 1e-20 })).toThrow(RangeError);
  });

  it("rejects a shortened final step that underflows half-step squared", () => {
    expect(() =>
      runFreeFall({ ...fall, durationS: 2 ** -600, timestepS: 1 / 128 }),
    ).toThrow(RangeError);
  });

  it("rejects array inputs passed as benchmark parameter objects", () => {
    expect(() => validateFreeFallParameters([] as unknown as FreeFallParameters)).toThrow(
      new TypeError("parameters must be an object"),
    );
  });
});

describe("canonical gravity domain for falling-chain benchmarks", () => {
  const maximum = 1_000;
  const ulp = 2 ** -43; // Binary64 spacing at 1,000 m/s².
  const timestepS = 2 ** -16;

  it.each([maximum - ulp, maximum])("preserves gravity of %s m/s²", (gravityMS2) => {
    const free = runFreeFall({ ...fall, timestepS, gravityMS2, durationS: timestepS });
    expect(free.gravityMS2).toBe(gravityMS2);
    expect(free.maxTensionN).toBe(0);
    const supported = runSupportedUDrop({ ...drop, timestepS, gravityMS2 });
    expect(supported.durationS).toBe(0.5 * Math.sqrt(drop.lengthM / gravityMS2));
    expect(supported.supportImpulseNs[1]).toBeGreaterThan(0);
  });

  it("rejects the first unsupported gravity in free fall", () => {
    expect(() => runFreeFall({ ...fall, timestepS, gravityMS2: maximum + ulp }))
      .toThrow(/gravityMS2/);
  });

  it("rejects the first unsupported gravity in the U-drop", () => {
    expect(() => runSupportedUDrop({ ...drop, timestepS, gravityMS2: maximum + ulp }))
      .toThrow(/gravityMS2/);
  });
});
