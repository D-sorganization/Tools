import { describe, expect, it } from "vitest";
import anchorLimits from "./__fixtures__/falling_chain_anchor_limits.json";
import { rattleStep, totalEnergyJ } from "./fallingChainRattleCore";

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

describe("ChainMesh input constraints before the first RATTLE kick", () => {
  it.each([1, -1])("checks relative length on the second link, sign %s", (sign) => {
    const topology = { ...free, linkLengthsM: [1, 8], nodeMassesKg: [1, 1, 1] };
    const start = (drift: number) => ({
      positionsM: [[0, 0], [1, 0], [1, 8 * (1 + sign * drift)]],
      velocitiesMs: [[0, 0], [0, 0], [0, 0]],
    } as const);
    // Adjacent powers of two on opposite sides of the 1e-10 drift limit.
    expect(() => rattleStep(topology, start(2 ** -34), dt, 0)).not.toThrow();
    expect(() => rattleStep(topology, start(2 ** -33), dt, 0)).toThrow(/link lengths/);
  });

  it.each([
    { length: 1, transverse: 0, gravity: 1, scale: 1 },
    { length: 8, transverse: 0, gravity: 0.5, scale: 2 },
    { length: 8, transverse: 4, gravity: 0, scale: 4 },
  ])("checks both signs of Jv at Vc = $scale", ({ length, transverse, gravity, scale }) => {
    const topology = { ...free, linkLengthsM: [length] };
    const start = (along: number) => ({
      positionsM: [[0, 0], [length, 0]],
      velocitiesMs: [[0, transverse], [along, transverse]],
    } as const);
    // Binary64 spacing at 1e-10 is 2^-86. The extra kinetic term rounds away.
    for (const sign of [-1, 1]) {
      const limit = sign * scale * 1e-10;
      const outside = limit + sign * scale * 2 ** -86;
      expect(() => rattleStep(topology, start(limit), dt, gravity)).not.toThrow();
      expect(() => rattleStep(topology, start(outside), dt, gravity)).toThrow(/tangency/);
    }
  });

  it("weights transverse speed by each node's mass", () => {
    const state = { ...hanging, velocitiesMs: [[0, 0], [4, 3e-10]] } as const;
    // Swapping the 1 and 3 kg nodes changes Vc from 2 to sqrt(12).
    const lightTip = { ...free, nodeMassesKg: [3, 1] };
    const heavyTip = { ...free, nodeMassesKg: [1, 3] };
    expect(() => rattleStep(lightTip, state, dt, 1)).toThrow(/tangency/);
    expect(() => rattleStep(heavyTip, state, dt, 1)).not.toThrow();
  });

  it("rejects a nonfinite total mass before it masks the kinetic scale", () => {
    const topology = { ...free, nodeMassesKg: [2 ** 1023, 2 ** 1023] };
    expect(() => rattleStep(topology, hanging, dt, 1)).toThrow(/mass/);
  });

  it("rejects axial motion from rest even when its kinetic energy rounds to zero", () => {
    const state = { ...hanging, velocitiesMs: [[0, 0], [0, 2 ** -600]] } as const;
    expect(() => rattleStep(free, state, dt, 0)).toThrow(/kinetic energy/);
  });
});

describe("mass-weighted launch energy at the binary64 limits", () => {
  const translating = (speed: number) => ({
    ...hanging, velocitiesMs: [[speed, 0], [speed, 0]],
  } as const);

  it("retains the smallest representable combined kinetic energy", () => {
    // Each 1 kg node contributes half a subnormal spacing.
    const state = translating(2 ** -537);
    expect(totalEnergyJ(free, state, 0)).toBe(Number.MIN_VALUE);
    expect(() => rattleStep(free, translating(2 ** -538), dt, 0)).toThrow(/kinetic energy/);
  });

  it("accepts exact translation at the first resolvable speed", () => {
    const state = translating(2 ** -537);
    const step = rattleStep(free, state, dt, 0);
    expect(step.state.velocitiesMs).toEqual(state.velocitiesMs);
    expect(step.state.positionsM).toEqual([[2 ** -544, 0], [2 ** -544, -1]]);
    expect(step.linkTensionsN).toEqual([0]);
  });

  it("preserves a finite energy when twice the total overflows", () => {
    const topology = { ...free, nodeMassesKg: [2 ** 1021, 2 ** 1021] };
    expect(totalEnergyJ(topology, translating(2), 0)).toBe(2 ** 1023);
    const step = rattleStep(topology, translating(2), dt, 0);
    expect(step.state.positionsM).toEqual([[1 / 64, 0], [1 / 64, -1]]);
    expect(step.state.velocitiesMs).toEqual(translating(2).velocitiesMs);
    expect(step.linkTensionsN).toEqual([0]);
  });
});

describe("initial link scales and pinned ChainMesh parity", () => {
  it.each([0, 1])("rejects overflowing total length at gravity %s", (gravity) => {
    const topology = {
      ...free, nodeMassesKg: [1, 1, 1], linkLengthsM: [Number.MAX_VALUE, Number.MAX_VALUE],
    };
    const state = {
      positionsM: [[0, 0], [1, 0], [2, 0]],
      velocitiesMs: [[0, 0], [0, 0], [0, 0]],
    } as const;
    expect(() => rattleStep(topology, state, dt, gravity)).toThrow(/total length/);
  });

  it("rejects nonfinite chord length between finite coordinates", () => {
    const radius = 2 ** 1023;
    const state = { ...hanging, positionsM: [[-radius, 0], [radius, 0]] } as const;
    expect(() => rattleStep(free, state, dt, 0)).toThrow(/link chord length/);
  });

  it("reads masses from a topology with a prototype accessor", () => {
    class Rod {
      readonly linkLengthsM = [1];
      readonly fixedNodeIndices = [0];
      get nodeMassesKg() { return [3, 1]; }
    }
    expect(rattleStep(new Rod(), hanging, dt, 0).state).toEqual(hanging);
  });

  it.each(anchorLimits)("includes the $anchorKg kg fixed mass in Vc", (row) => {
    const topology = { ...pinned, nodeMassesKg: [row.anchorKg, 1] };
    const start = (axial: number) => ({
      ...hanging, velocitiesMs: [[0, 0], [4, axial]],
    } as const);
    for (const sign of [-1, 1]) {
      expect(() => rattleStep(topology, start(sign * row.limitMs), dt, 0)).not.toThrow();
      expect(() => rattleStep(topology, start(sign * row.outsideMs), dt, 0)).toThrow(/tangency/);
    }
  });
});
