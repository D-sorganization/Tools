import { describe, expect, it } from "vitest";
import type { ChainState, StepResult, Vec2 } from "./fallingChainRattleValidation";
import { ChainBalance } from "./fallingChainBalance";
import { rattleStep } from "./fallingChainRattleCore";

const rod = { linkLengthsM: [2], nodeMassesKg: [2, 2], fixedNodeIndices: [0] };
const rest = { positionsM: [[1, 0], [3, 0]], velocitiesMs: [[0, 0], [0, 0]] } as const;

const accepted: StepResult = { state: rest, linkTensionsN: [0], supportImpulseNs: [[0, 4], [0, 0]] };

function expectAtomicRejection(step: StepResult, reason: RegExp, dt = 0.5) {
  const balance = new ChainBalance(rod, rest, 2);
  const reference = new ChainBalance(rod, rest, 2);
  balance.record(accepted, 0.5);
  reference.record(accepted, 0.5);
  expect(() => balance.record(step, dt)).toThrow(reason);
  expect(balance.supportImpulseNs).toEqual(reference.supportImpulseNs);
  expect(balance.peaks).toEqual(reference.peaks);
  // An invisible change to expected momentum or the previous state affects the next sample.
  balance.record(accepted, 0.5);
  reference.record(accepted, 0.5);
  expect(balance.peaks).toEqual(reference.peaks);
  expect(balance.supportImpulseNs).toEqual(reference.supportImpulseNs);
}

describe("RATTLE balance diagnostics", () => {
  it.each([0, 2 ** 40, -(2 ** 40), 2 ** 42, 2 ** 44, -(2 ** 44)])(
    "counts the recorded free-fall drop from height %s", (height) => {
      const free = { linkLengthsM: [1], nodeMassesKg: [1, 2], fixedNodeIndices: [] };
      const start: ChainState = {
        positionsM: [[0, height], [1, height]],
        velocitiesMs: [[1 / 16, 0], [1 / 16, 0]],
      };
      const dt = 1 / 64;
      const gravity = 4;
      const balance = new ChainBalance(free, start, gravity);
      const step = rattleStep(free, start, dt, gravity);
      balance.record(step, dt);
      // At either large offset the recorded fall vanishes, leaving ΔK / (M g L).
      const resolved = Math.abs(height) <= 2 ** 42;
      expect(step.state.positionsM[0][1] - height).toBe(resolved ? -1 / 2048 : 0);
      expect(step.state.velocitiesMs[0][1]).toBe(-1 / 16);
      expect(balance.peaks.energyResidual).toBe(resolved ? 0 : 1 / 2048);
    },
  );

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
    expectAtomicRejection({ ...accepted, supportImpulseNs: impulses as Vec2[] }, /supportImpulseNs/);
  });

  it.each<{ label: string; state: ChainState; reason: RegExp }>([
    { label: "short positions", state: { ...rest, positionsM: [[1, 0]] }, reason: /positionsM/ },
    { label: "short velocities", state: { ...rest, velocitiesMs: [[0, 0]] }, reason: /velocitiesMs/ },
    {
      label: "nonfinite velocity",
      state: { ...rest, velocitiesMs: [[0, 0], [NaN, 0]] },
      reason: /velocitiesMs/,
    },
    {
      label: "energy overflow",
      state: { ...rest, velocitiesMs: [[0, 0], [1e200, 0]] },
      reason: /energyResidual/,
    },
  ])("preserves prior measurements after $label", ({ state, reason }) => {
    expectAtomicRejection({ ...accepted, state, supportImpulseNs: [[1, 3], [0, 0]] }, reason);
  });

  it("discards the entire step when finite inputs overflow the gravity impulse", () => {
    expectAtomicRejection(accepted, /finite/, Number.MAX_VALUE);
  });

  it("rejects support overflow even when the total external impulse cancels exactly", () => {
    const vertical = { ...rest, positionsM: [[0, 0], [0, 2]] } as const;
    const balance = new ChainBalance(rod, vertical, 2);
    const dt = 2 ** 1020;
    const support = 8 * dt; // Total weight is 8 N, with no moment about the origin.
    const step = { ...accepted, state: vertical, supportImpulseNs: [[0, support], [0, 0]] } as const;
    balance.record(step, dt);
    expect(balance.peaks.linearMomentumResidual).toBe(0);
    expect(() => balance.record(step, dt)).toThrow(/supportImpulseNs/);
    expect(balance.supportImpulseNs).toEqual([0, support]);
    expect(balance.peaks.linearMomentumResidual).toBe(0);
  });

  it("refuses undefined or overflowing normalization", () => {
    expect(() => new ChainBalance(rod, rest, 0)).toThrow(RangeError);
    expect(() => new ChainBalance(rod, rest, Number.MAX_VALUE)).toThrow(RangeError);
  });
});

describe("launch topology survives caller buffer reuse", () => {
  it("uses the same mass sample for launch work and every later measurement", () => {
    class TranslatingRod {
      readonly linkLengthsM = [2];
      readonly fixedNodeIndices: number[] = [];
      reads = 0;

      get nodeMassesKg() {
        return ++this.reads === 1 ? [2, 2] : [1, 1];
      }
    }
    const start = { ...rest, velocitiesMs: [[1, 0], [1, 0]] } as const;
    const mesh = new TranslatingRod();
    const balance = new ChainBalance(mesh, start, 0);
    // Stopping both masses without an impulse removes 2 J and 4 kg·m/s.
    balance.record({ state: rest, supportImpulseNs: [[0, 0], [0, 0]], linkTensionsN: [0] }, 1);
    expect(balance.peaks.energyResidual).toBe(1 / 2);
    expect(balance.peaks.linearMomentumResidual).toBe(1);
    expect(mesh.reads).toBe(1);
  });

  it("measures a stretched free-falling rod against its prescribed length", () => {
    const linkLengthsM = [2];
    const balance = new ChainBalance({ ...rod, linkLengthsM, fixedNodeIndices: [] }, rest, 2);
    linkLengthsM[0] = 3;
    // The centre follows exact free fall for half a second. Only the length is wrong.
    balance.record({
      state: { positionsM: [[0.5, -0.25], [3.5, -0.25]], velocitiesMs: [[0, -1], [0, -1]] },
      supportImpulseNs: [[0, 0], [0, 0]],
      linkTensionsN: [0],
    }, 0.5);
    expect(balance.peaks).toEqual({
      energyResidual: 0,
      linearMomentumResidual: 0,
      angularMomentumResidual: 0,
      maxRelativeLinkDrift: 1 / 2,
      maxTangencyError: 0,
    });
  });

  it("detects a missing support impulse even when the caller halves both masses", () => {
    const nodeMassesKg = [2, 2];
    const vertical = { ...rest, positionsM: [[1, 0], [1, -2]] } as const;
    const balance = new ChainBalance({ ...rod, nodeMassesKg }, vertical, 2);
    nodeMassesKg.fill(1);
    // A 4 kg chain needs 4 N·s at x = 1 m. Supplying only half leaves both gaps at 2.
    balance.record({
      state: vertical, supportImpulseNs: [[0, 2], [0, 0]], linkTensionsN: [4],
    }, 0.5);
    expect(balance.peaks.linearMomentumResidual).toBe(1 / 4);
    expect(balance.peaks.angularMomentumResidual).toBe(1 / 8);
  });
});

describe("fixed support constraints", () => {
  it.each([1, -(2 ** -42), Number.MIN_VALUE])(
    "rejects a fixed end moving at %s m/s before the first kick", (speed) => {
      const topology = { ...rod, fixedNodeIndices: [1] };
      const state = { ...rest, velocitiesMs: [[0, 0], [0, speed]] } as const;
      expect(() => rattleStep(topology, state, 1 / 64, 2)).toThrow(/at rest/);
      expect(() => new ChainBalance(topology, state, 2)).toThrow(/at rest/);
    },
  );

  it("rejects a moving support without applying its impulse", () => {
    const state = { ...rest, velocitiesMs: [[1, 0], [1, 0]] } as const;
    expectAtomicRejection({ ...accepted, state }, /at rest/);
  });

  it.each([1, Number.EPSILON])("rejects a rigid shift of %s m at a fixed support", (dx) => {
    const state = { ...rest, positionsM: [[1 + dx, 0], [3 + dx, 0]] } as const;
    expectAtomicRejection({ ...accepted, state }, /anchor/);
  });

  it("keeps the original support at rest if the index array is reused", () => {
    const fixedNodeIndices = [0];
    const balance = new ChainBalance({ ...rod, fixedNodeIndices }, rest, 2);
    fixedNodeIndices.length = 0;
    const state = { ...rest, velocitiesMs: [[0, 1], [0, 0]] } as const;
    expect(() => balance.record({ ...accepted, state }, 0.5)).toThrow(/at rest/);
  });

  it("preserves the support moment arm after rejecting a reused position buffer", () => {
    const positionsM: [number, number][] = [[1, 0], [3, 0]];
    const balance = new ChainBalance(rod, { ...rest, positionsM }, 2);
    positionsM[0][0] = 2;
    expect(() => balance.record({ ...accepted, state: { ...rest, positionsM } }, 0.5))
      .toThrow(/anchor/);
    const reference = new ChainBalance(rod, rest, 2);
    reference.record(accepted, 0.5);
    balance.record(accepted, 0.5);
    expect(balance.peaks).toEqual(reference.peaks);
  });

  it("compares the pin with its original coordinates even if the input is reused", () => {
    const positionsM: [number, number][] = [[1, 0], [3, 0]];
    const state = { ...rest, positionsM };
    const balance = new ChainBalance(rod, state, 2);
    positionsM[0][1] = 1;
    positionsM[1][1] = 1;
    expect(() => balance.record({ ...accepted, state }, 0.5)).toThrow(/anchor/);
  });
});

describe("support impulses belong only to fixed nodes", () => {
  it("refuses a stationary unsupported rod even when invented reactions cancel gravity", () => {
    const free = { ...rod, fixedNodeIndices: [] };
    const balance = new ChainBalance(free, rest, 2);
    // Each 2 kg mass receives −2 N·s from gravity. The fake impulses also
    // cancel its moment exactly, leaving all five measured residuals zero.
    const fake: StepResult = { ...accepted, supportImpulseNs: [[0, 2], [0, 2]] };
    expect(() => balance.record(fake, 0.5)).toThrow(/supportImpulseNs\[0\]/);
    const falling = rattleStep(free, rest, 0.5, 2);
    balance.record(falling, 0.5);
    expect(balance.supportImpulseNs).toEqual([0, 0]);
    expect(Object.values(balance.peaks)).toEqual([0, 0, 0, 0, 0]);
  });

  it.each([[1, 0], [0, -1], [0, Number.MIN_VALUE]])(
    "rejects a free tip impulse (%s, %s) without committing the base kick", (x, y) => {
      expectAtomicRejection(
        { ...accepted, supportImpulseNs: [[1, 3], [x, y]] },
        /supportImpulseNs\[1\]/,
      );
    },
  );

  it("rejects relocation of support load even at unchanged total force and moment", () => {
    // A symmetric V of 3-4-5 links holds three 2 kg masses in g = 2 m/s².
    // Each link supplies half the middle weight, so T = 2 / (4/5) N.
    const vShape = { linkLengthsM: [5, 5], nodeMassesKg: [2, 2, 2], fixedNodeIndices: [0, 2] };
    const state = {
      positionsM: [[-3, 4], [0, 0], [3, 4]],
      velocitiesMs: [[0, 0], [0, 0], [0, 0]],
    } as const;
    const balance = new ChainBalance(vShape, state, 2);
    const equilibrium = {
      state, linkTensionsN: [2.5, 2.5], supportImpulseNs: [[-0.75, 3], [0, 0], [0.75, 3]],
    } as const;
    // Moving 1 N·s from each pin to the centre changes neither global balance.
    expect(() => balance.record({
      ...equilibrium, supportImpulseNs: [[-0.75, 2], [0, 2], [0.75, 2]],
    }, 0.5)).toThrow(/supportImpulseNs\[1\]/);
    balance.record(equilibrium, 0.5);
    expect(balance.supportImpulseNs).toEqual([0, 6]);
    expect(Object.values(balance.peaks)).toEqual([0, 0, 0, 0, 0]);
  });

  it("uses the launch support set even when the caller reuses the index array", () => {
    const fixedNodeIndices = [1];
    const balance = new ChainBalance({ ...rod, fixedNodeIndices }, rest, 2);
    fixedNodeIndices[0] = 0;
    expect(() => balance.record(accepted, 0.5)).toThrow(/supportImpulseNs\[0\]/);
    balance.record({ ...accepted, supportImpulseNs: [[-0, 0], [0, 4]] }, 0.5);
    expect(balance.supportImpulseNs).toEqual([0, 4]);
  });
});
