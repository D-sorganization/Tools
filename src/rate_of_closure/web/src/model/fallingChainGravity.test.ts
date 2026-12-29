import { describe, expect, it } from "vitest";

import { rattleStep, type ChainState } from "./fallingChainRattle";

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
