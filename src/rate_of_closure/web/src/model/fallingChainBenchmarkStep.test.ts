import { describe, expect, it } from "vitest";

import { runFreeFall, runSupportedUDrop, runTaperedWhip } from "./fallingChainRattle";
import {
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
