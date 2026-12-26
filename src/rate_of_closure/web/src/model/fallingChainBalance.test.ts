import { describe, expect, it } from "vitest";
import type { Vec2 } from "./fallingChainRattleValidation";
import { ChainBalance } from "./fallingChainBalance";

const rod = { linkLengthsM: [2], nodeMassesKg: [2, 2], fixedNodeIndices: [0] };
const rest = { positionsM: [[1, 0], [3, 0]], velocitiesMs: [[0, 0], [0, 0]] } as const;

describe("RATTLE balance diagnostics", () => {
  it("measures known errors at a displaced support and retains transient peaks", () => {
    // Inject a defective step. The two gravity kicks give moment -9, the
    // support gives +1, and the momentum defect is (4, 3). Vc = 2.
    const balance = new ChainBalance(rod, rest, 2);
    balance.record({
      state: { positionsM: [[1, 0], [4, 0]], velocitiesMs: [[0, 0], [2, 0]] },
      supportImpulseNs: [[0, 1], [0, 0]],
      linkTensionsN: [0],
    }, 0.5);
    expect(balance.peaks).toEqual({
      energyResidual: 1 / 4,
      linearMomentumResidual: 5 / 8,
      angularMomentumResidual: 1 / 2,
      maxRelativeLinkDrift: 1 / 2,
      maxTangencyError: 3 / 2,
    });
    balance.record({ state: rest, supportImpulseNs: [[0, 2], [0, 0]], linkTensionsN: [0] }, 0.25);
    expect(balance.peaks.energyResidual).toBe(1 / 4);
    expect(balance.peaks.maxTangencyError).toBe(3 / 2);
    expect(balance.supportImpulseNs).toEqual([0, 3]);
  });

  it.each([
    { label: "missing node", impulses: [[0, 1]] },
    { label: "extra node", impulses: [[0, 1], [0, 0], [0, 0]] },
    { label: "missing coordinate", impulses: [[0, 1], [0]] },
    { label: "nonfinite coordinate", impulses: [[0, 1], [NaN, 0]] },
    { label: "sparse node", impulses: Object.assign(new Array(2), { 0: [0, 1] }) },
  ])("rejects a $label before applying any impulse", ({ impulses }) => {
    const balance = new ChainBalance(rod, rest, 2);
    const step = { state: rest, linkTensionsN: [0], supportImpulseNs: impulses as Vec2[] };
    expect(() => balance.record(step, 0.5)).toThrow(/supportImpulseNs/);
    expect(balance.supportImpulseNs).toEqual([0, 0]);
    const valid = { ...step, supportImpulseNs: [[0, 4], [0, 0]] as const };
    balance.record(valid, 0.5);
    const fresh = new ChainBalance(rod, rest, 2);
    fresh.record(valid, 0.5);
    expect(balance.peaks).toEqual(fresh.peaks);
  });

  it("refuses undefined or overflowing normalization", () => {
    expect(() => new ChainBalance(rod, rest, 0)).toThrow(RangeError);
    expect(() => new ChainBalance(rod, rest, Number.MAX_VALUE)).toThrow(RangeError);
  });
});
