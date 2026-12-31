import { describe, expect, it, vi } from "vitest";

import fixture from "./__fixtures__/falling_chain_rattle_parity_v1.json";
import { ChainBalance } from "./fallingChainBalance";
import * as core from "./fallingChainRattleCore";
import { rattleStep, runFreeFall, type ChainState } from "./fallingChainRattle";

const freeRod = { linkLengthsM: [1], nodeMassesKg: [1, 2], fixedNodeIndices: [] };
const gravity = 1;

// One downward velocity spacing at each speed. Both half-kicks tie to the
// starting speed, while the full impulse and the parabolic drop are exact.
const cases = [
  { speed: 1, dt: 2 ** -53 },
  { speed: -1, dt: 2 ** -52 },
  { speed: 16, dt: 2 ** -49 },
  { speed: -16, dt: 2 ** -48 },
];

describe("unsupported RATTLE gravity step", () => {
  it.each(cases)("preserves the full gravity kick at $speed m/s", ({ speed, dt }) => {
    const height = -speed * dt;
    const state: ChainState = {
      positionsM: [[0, height], [1, height]],
      velocitiesMs: [[0, speed], [0, speed]],
    };
    const step = rattleStep(freeRod, state, dt, gravity);
    const expectedSpeed = speed - dt;
    const expectedHeight = -(dt ** 2) / 2;
    expect(step.state.velocitiesMs).toEqual([[0, expectedSpeed], [0, expectedSpeed]]);
    expect(step.state.positionsM).toEqual([[0, expectedHeight], [1, expectedHeight]]);
    expect(step.linkTensionsN).toEqual([0]);
    expect(step.supportImpulseNs).toEqual([[0, 0], [0, 0]]);
  });

  it("returns to the initial height when the step straddles the apex symmetrically", () => {
    // At an odd significand, adding and then subtracting half a spacing
    // rounds both ties to the same even neighbour.
    const height = 1 + Number.EPSILON;
    const dt = 2 ** -26;
    const state: ChainState = {
      positionsM: [[0, height], [1, height]],
      velocitiesMs: [[0, dt / 2], [0, dt / 2]],
    };
    const step = rattleStep(freeRod, state, dt, gravity);
    expect(step.state.positionsM).toEqual(state.positionsM);
    expect(step.state.velocitiesMs).toEqual([[0, -dt / 2], [0, -dt / 2]]);
  });
});

describe("binary64 position kick boundary", () => {
  const rest: ChainState = { positionsM: [[0, 0], [1, 0]], velocitiesMs: [[0, 0], [0, 0]] };
  const tie = 2 ** -537;

  it("rejects a direct step when half the squared timestep rounds to zero", () => {
    expect(() => rattleStep(freeRod, rest, tie, 8)).toThrow(/dtS/);
  });

  it("preserves the last bit when gravity restores a normal displacement", () => {
    // Rounding g times dt first loses the final bit of the exact product.
    const dt = 1.6 * 2 ** -516;
    const step = rattleStep(freeRod, rest, dt, 1000);
    const height = -(1.25 + Number.EPSILON) * 2 ** -1022;
    expect(step.state.positionsM).toEqual([[0, height], [1, height]]);
  });

  // At the next binary64 step, dt²/2 is just over half a subnormal unit.
  // Multiplying a rounded coefficient by g would give a full g units.
  it.each([[1, 1], [3, 2], [8, 4], [1000, 500]])(
    "rounds the physical displacement under gravity %s only after scaling",
    (acceleration, units) => {
      const dt = tie * (1 + Number.EPSILON);
      const step = rattleStep(freeRod, rest, dt, acceleration);
      const height = -units * Number.MIN_VALUE;
      const speed = -acceleration * dt;
      expect(step.state.positionsM).toEqual([[0, height], [1, height]]);
      expect(step.state.velocitiesMs).toEqual([[0, speed], [0, speed]]);
      expect(step.linkTensionsN).toEqual([0]);
    },
  );
});

it.each([-1, 0, 1])("resolves the launch plane at %i spacing from symmetric flight", (offset) => {
  const dt = 0.0005;
  // 0.0025 is exactly 5 * dt in binary64, with a spacing of 2^-61.
  const delta = offset * 2 ** -61;
  const speed = 0.0025 + delta;
  const state: ChainState = {
    positionsM: [[0, 0], [1, 0]],
    velocitiesMs: [[0, speed], [0, speed]],
  };
  const step = rattleStep(freeRod, state, dt, 10);
  expect(step.state.positionsM).toEqual([[0, delta * dt], [1, delta * dt]]);
  expect(step.linkTensionsN).toEqual([0]);
});

describe("shared RATTLE diagnostics", () => {
  it("measures the nonzero launch defect before projection", () => {
    const norm = fixture.parameters.whip.velocity_norm;
    expect(norm.speed_m_s).toBe("sqrt(max(g*L, 2*W_in/M))");
    expect(norm.peak_error).toBe("max_{t,i} abs(J_i v)/(d_i*V_c)");
    const probe = fixture.tangency_probe;
    const topology = { linkLengthsM: [probe.link_m], nodeMassesKg: [1, 1], fixedNodeIndices: [] };
    const balance = new ChainBalance(topology, {
      positionsM: [[0, 0], [probe.link_m, 0]],
      velocitiesMs: [[0, 0], [probe.relative_speed_m_s, 0]],
    }, probe.gravity_m_s2);
    // d = 2, V_c = 4 and Jv = 2^-33.
    expect(probe.peak_error).toBe(2 ** -36);
    expect(balance.peaks.maxTangencyError).toBe(probe.peak_error);
  });

  it("bounds every node's mean acceleration error on the shared flight", () => {
    const input = fixture.parameters.free_fall;
    const result = runFreeFall({
      timestepS: input.timestep_s, links: input.links, lengthM: input.length_m,
      totalMassKg: input.total_mass_kg, gravityMS2: input.gravity_m_s2,
    });
    expect(result.maxMeanAccelerationErrorMS2).toBeLessThanOrEqual(1e-10 * input.gravity_m_s2);
  });

  it("detects a common transient error even when the final velocities agree", () => {
    const timestepS = 1 / 128;
    const actual = core.rattleStep;
    const spy = vi.spyOn(core, "rattleStep").mockImplementationOnce((mesh, start, dt, g) => {
      const step = actual(mesh, start, dt, g);
      const velocitiesMs = step.state.velocitiesMs.map(([x, y]) => [x + 3 * dt, y + 4 * dt] as const);
      // Restore the undisturbed trajectory for the final partial step.
      spy.mockImplementationOnce((topology, _state, last, gravityMS2) =>
        actual(topology, step.state, last, gravityMS2));
      return { ...step, state: { ...step.state, velocitiesMs } };
    });
    try {
      const result = runFreeFall({
        timestepS, durationS: 1.5 * timestepS, gravityMS2: 8, lengthM: 1, totalMassKg: 1, links: 8,
      });
      expect(result.nodeAccelerationSpreadMS2).toBe(0);
      expect(result.maxMeanAccelerationErrorMS2).toBe(5);
    } finally {
      spy.mockRestore();
    }
  });
});
