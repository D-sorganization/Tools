import { describe, expect, it } from "vitest";

import { applyRotation, IDENTITY_ROTATION, rodrigues, slerpRotation } from "./rotation";

describe("Rodrigues rotation", () => {
  it("retains the mixed-axis term even when cosine rounds to one", () => {
    const step = 2 ** -42;
    const rotation = rodrigues([3, 4, 0], step);
    // The exact xy term is (3/5)(4/5)·2 sin²(5·step/2).
    const expected = (24 / 25) * Math.sin(5 * step / 2) ** 2;
    expect(rotation[0][1]).toBe(expected);
    expect(rotation[1][0]).toBe(expected);
  });

  it("distinguishes a nonzero angular step from rest for both time directions", () => {
    const step = 2 ** -42;
    for (const time of [step, -step]) {
      const rotation = rodrigues([0, 1, 0], time);
      expect(rotation[0][2]).toBe(Math.sin(time));
      expect(rotation[2][0]).toBe(-Math.sin(time));
    }
    expect(rodrigues([0, 0, 0], step)).toEqual(IDENTITY_ROTATION);
    expect(rodrigues([1, 0, 0], 0)).toEqual(IDENTITY_ROTATION);
  });
});

describe("rotation interpolation", () => {
  it("uses the shortest proper-rotation arc through an exact half-turn", () => {
    const halfTurn = rodrigues([0, 0, 1], Math.PI);
    const midpoint = slerpRotation(IDENTITY_ROTATION, halfTurn, 0.5);

    expect(applyRotation(midpoint, [1, 0, 0])).toEqual([
      expect.closeTo(0, 12), expect.closeTo(1, 12), expect.closeTo(0, 12),
    ]);
  });

  it("rejects extrapolation", () => {
    expect(() => slerpRotation(IDENTITY_ROTATION, IDENTITY_ROTATION, 1.01))
      .toThrow(/alpha/);
  });
});
