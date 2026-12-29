import { describe, expect, it } from "vitest";
import { rattleStep } from "./fallingChainRattleCore";

const hanging = {
  positionsM: [[0, 0], [0, -1]],
  velocitiesMs: [[0, 0], [0, 0]],
} as const;
const pinned = { linkLengthsM: [1], nodeMassesKg: [1, 1], fixedNodeIndices: [0] };
const free = { ...pinned, fixedNodeIndices: [] };
const dt = 1 / 128;

function rodAtRest(exponent: number) {
  const length = 2 ** exponent;
  const topology = { ...free, linkLengthsM: [length] };
  const state = { ...hanging, positionsM: [[0, 0], [0, -length]] } as const;
  return { topology, state };
}

describe("finite RATTLE step contract", () => {
  it("rejects infinite support impulse even when the tip stays at rest", () => {
    const topology = { ...pinned, nodeMassesKg: [2 ** 1023, 1] };
    expect(() => rattleStep(topology, hanging, dt, 512)).toThrow(/supportImpulseNs/);
  });

  it("rejects an unrepresentable tension even if the impulse fits", () => {
    // The vertical velocity kick gives 2^995 N s, but the force is 2^1025 N.
    const topology = { ...pinned, nodeMassesKg: [1, 2 ** 1020] };
    expect(() => rattleStep(topology, hanging, 2 ** -30, 32)).toThrow(/linkTensionsN/);
  });

  it("rejects nonfinite projected velocities after the second gravity kick", () => {
    const speed = -(2 ** 1023) * (2 - 3 / 256);
    const falling = {
      positionsM: [[0, 0], [1, 0]],
      velocitiesMs: [[0, speed], [0, speed]],
    } as const;
    expect(() => rattleStep(free, falling, 1 / 64, 2 ** 1023)).toThrow(/finite/);
  });

  it.each([0, 1])("detects an infinite pivot at link %s even for zero RHS", (index) => {
    const tiny = 2 ** -1023;
    const masses = index === 0 ? [tiny, tiny, 1] : [1, tiny, tiny];
    const topology = { ...free, nodeMassesKg: masses, linkLengthsM: [1, 1] };
    const state = {
      positionsM: [[0, 0], [1, 0], [1, 1]],
      velocitiesMs: [[0, 0], [0, 0], [0, 0]],
    } as const;
    expect(() => rattleStep(topology, state, dt, 0)).toThrow(/finite/);
  });

  it("rejects a lost squared-length tolerance before it masks a stretched link", () => {
    const length = 2 ** -535;
    const stretched = length * (1 + 2 ** -15);
    expect(stretched ** 2).toBe(length ** 2);
    const topology = { ...free, linkLengthsM: [length] };
    const state = { ...hanging, positionsM: [[0, 0], [0, -stretched]] } as const;
    expect(() => rattleStep(topology, state, dt, 0)).toThrow(/squared.length/);
  });

  it("never accepts an infinite defect against an infinite tolerance", () => {
    const topology = { ...free, linkLengthsM: [2 ** 512] };
    expect(() => rattleStep(topology, hanging, dt, 0)).toThrow(/squared.length/);
  });

  it("retains a representable large force and the corresponding impulse", () => {
    const topology = { ...pinned, nodeMassesKg: [1, 2 ** 1020] };
    const step = rattleStep(topology, hanging, 2 ** -30, 4);
    expect(step.linkTensionsN).toEqual([2 ** 1022]);
    expect(step.supportImpulseNs[0][1]).toBe(2 ** 992);
  });

  // At 2^-518 the defect bound rounds to zero. At 2^512 the square overflows.
  // Even an exactly matching chord cannot certify closure with either bound.
  it.each([-518, 512])("refuses unresolved rest at length 2^%s", (exponent) => {
    const { topology, state } = rodAtRest(exponent);
    expect(() => rattleStep(topology, state, dt, 0)).toThrow(/squared.length/);
  });

  it.each([-517, -450, 0, 450, 511])("preserves exact rest at length 2^%s", (exponent) => {
    const { topology, state } = rodAtRest(exponent);
    const step = rattleStep(topology, state, dt, 0);
    expect(step.state).toEqual(state);
    expect(step.linkTensionsN).toEqual([0]);
    expect(step.supportImpulseNs).toEqual([[0, 0], [0, 0]]);
  });
});
