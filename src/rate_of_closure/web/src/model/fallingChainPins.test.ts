import { describe, expect, it } from "vitest";

import { ChainBalance } from "./fallingChainBalance";
import { rattleStep, type ChainState, type ChainTopology } from "./fallingChainRattle";

const dt = 1 / 128;
const gravity = 8;
const topology: ChainTopology = {
  linkLengthsM: [1, 1, 1],
  nodeMassesKg: [1, 2, 4, 8],
  fixedNodeIndices: [2, 1],
};
const horizontal: ChainState = {
  positionsM: [[0, 0], [1, 0], [2, 0], [3, 0]],
  velocitiesMs: [[0, 0], [0, 0], [0, 0], [0, 0]],
};

describe("adjacent fixed supports in the Python RATTLE convention", () => {
  it("assigns all weight to the anchors of a fully fixed chain", () => {
    const fixed = { ...topology, fixedNodeIndices: [0, 1, 2, 3] };
    const step = rattleStep(fixed, horizontal, dt, gravity);
    expect(step.state).toEqual(horizontal);
    expect(step.linkTensionsN).toEqual([0, 0, 0]);
    expect(step.supportImpulseNs).toEqual([[0, 1 / 16], [0, 1 / 8], [0, 1 / 4], [0, 1 / 2]]);
    const balance = new ChainBalance(fixed, horizontal, gravity);
    balance.record(step, dt);
    expect(balance.supportImpulseNs).toEqual([0, 15 / 16]);
    expect(Object.values(balance.peaks)).toEqual([0, 0, 0, 0, 0]);
  });

  it("leaves each swinging tail identical to its isolated one-link solve", () => {
    const step = rattleStep(topology, horizontal, dt, gravity);
    expect(step.linkTensionsN[1]).toBe(0);
    for (const start of [0, 2]) {
      const end = start + 2;
      const isolated = rattleStep(
        {
          linkLengthsM: [1],
          nodeMassesKg: topology.nodeMassesKg.slice(start, end),
          fixedNodeIndices: [start === 0 ? 1 : 0],
        },
        {
          positionsM: horizontal.positionsM.slice(start, end),
          velocitiesMs: horizontal.velocitiesMs.slice(start, end),
        },
        dt, gravity,
      );
      expect(step.state.positionsM.slice(start, end)).toEqual(isolated.state.positionsM);
      expect(step.state.velocitiesMs.slice(start, end)).toEqual(isolated.state.velocitiesMs);
      expect(step.supportImpulseNs.slice(start, end)).toEqual(isolated.supportImpulseNs);
      expect(step.linkTensionsN[start]).toBe(isolated.linkTensionsN[0]);
    }
    // Both horizontal links must undergo position and velocity projection.
    expect(step.state.positionsM[0]).toEqual([2 ** -25, -(2 ** -12)]);
    expect(step.state.velocitiesMs[0][0]).toBeGreaterThan(0);
  });

  const vertical: ChainState = {
    ...horizontal,
    positionsM: [[0, 1], [0, 0], [1, 0], [1, -1]],
  };

  it("transmits compression and tension to separate supports", () => {
    const step = rattleStep(topology, vertical, dt, gravity);
    expect(step.supportImpulseNs).toEqual([[0, 0], [0, 3 / 16], [0, 3 / 4], [0, 0]]);
    expect(step.linkTensionsN[0]).toBeCloseTo(-8, 12);
    expect(step.linkTensionsN[1]).toBe(0);
    expect(step.linkTensionsN[2]).toBeCloseTo(64, 12);
  });

  it.each([2 ** -29, 2 ** -40, 2 ** -41])(
    "retains signed static loads through short Python benchmark steps of %s s", (stepS) => {
      const step = rattleStep(topology, vertical, stepS, gravity);
      expect(step.state).toEqual(vertical);
      expect(step.linkTensionsN).toEqual([-8, 0, 64]);
      expect(step.supportImpulseNs).toEqual([[0, 0], [0, 24 * stepS], [0, 96 * stepS], [0, 0]]);
    },
  );

  it.each([-1, 1])("fails closed outside the fixed squared-length bound (%i)", (sign) => {
    // Inside launch drift but beyond SHAKE accuracy. Neither anchor can move.
    const fixed = { ...topology, linkLengthsM: [1, 1 + sign * 2 ** -40, 1] };
    expect(() => rattleStep(fixed, horizontal, dt, gravity)).toThrow(/fixed.*cannot close/);
  });

  it("retains an admissible nonzero fixed defect without inventing tension", () => {
    const fixed = { ...topology, linkLengthsM: [1, 1 + 2 ** -42, 1] };
    expect(rattleStep(fixed, horizontal, dt, gravity)).toEqual(
      rattleStep(topology, horizontal, dt, gravity),
    );
  });
});
