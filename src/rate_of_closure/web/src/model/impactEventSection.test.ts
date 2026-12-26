import { describe, expect, it } from "vitest";

import { eventProjection, eventTimeShiftRow, transversality } from "./impactMapJacobians";

describe("impact event section at float64 scale limits (#6383)", () => {
  it.each([1e200, 1e-170, 1e300, Number.MIN_VALUE])(
    "keeps head-on and orthogonal crossings distinct at scale %s", (scale) => {
      expect(transversality([scale, 0], [scale, 0])).toBe(1);
      expect(transversality([scale, 0], [0, scale])).toBe(0);
    },
  );

  // Same directions and scales as the Python oracle in test_impact_event_section_6383.
  // g·f = 12, |g|² = 14, |f|² = 21 before scaling.
  it.each([
    [1e200, 1e200], [1e200, 1], [1, 1e200],
    [1e-170, 1e170], [1e170, 1e-170], [1e154, 1e154],
  ])("preserves the section for gradient scale %s and flow scale %s", (gs, fs) => {
    const gradient = [gs, 2 * gs, 3 * gs];
    const flow = [2 * fs, -fs, 4 * fs];
    expect(transversality(gradient, flow)).toBeCloseTo(12 / Math.sqrt(14 * 21), 12);
    const projection = eventProjection(gradient, flow);
    const shift = eventTimeShiftRow(gradient, flow);
    const expected = [[10, -4, -6], [1, 14, 3], [-4, -8, 0]];
    for (const [i, row] of projection.entries()) {
      expect(shift[i] * fs).toBeCloseTo(-(i + 1) / 12, 12);
      row.forEach((value, j) => expect(value).toBeCloseTo(expected[i][j] / 12, 12));
    }
  });

  it("keeps the explicit event rate in the denominator when the sum overflows", () => {
    const scale = 2 ** 1023;
    expect(eventTimeShiftRow([scale], [1], scale)).toEqual([-0.5]);
    expect(eventProjection([scale], [1], scale)).toEqual([[0.5]]);
    expect(() => eventTimeShiftRow([scale], [1], -scale)).toThrow(/transversal/);
  });

  it("keeps the absolute rejection floor and rejects tangencies", () => {
    expect(() => eventProjection([1e-170], [1e-170])).toThrow(/transversal/);
    expect(() => eventProjection([1e200, 0], [0, 1e200])).toThrow(/transversal/);
  });

  it("can project even when the physical time shift overflows", () => {
    expect(eventProjection([1e308], [1e-309])).toEqual([[0]]);
    expect(() => eventTimeShiftRow([1e308], [1e-309])).toThrow(RangeError);
  });

  it("does not silently erase a small component in a mixed-scale projection", () => {
    const projected = eventProjection([1e-308, 0], [1e308, 1e308]);
    expect(projected).toEqual([[0, 0], [-1, 1]]);
  });

  it("matches the Python oracle on opposite sides of the absolute crossing floor", () => {
    const gradient = [2 ** -1062, 0];
    const flow = [2 ** 1023, -(2 ** 1023)];
    // g·f = 2^-39. Halving the gradient gives 2^-40, below 1e-12.
    expect(eventProjection(gradient, flow)).toEqual([[0, 0], [1, 1]]);
    const shift = eventTimeShiftRow(gradient, flow);
    expect(shift[0]).toBe(-(2 ** -1023));
    expect(shift[1] === 0).toBe(true);
    expect(() => eventProjection([2 ** -1063, 0], flow)).toThrow(/transversal/);
  });

  it("distinguishes representable and overflowing shifts for the same subnormal flow scale", () => {
    const large = 2 ** 1023;
    const small = 2 ** -1024;
    expect(eventProjection([large], [small])).toEqual([[0]]);
    expect(() => eventTimeShiftRow([large], [small])).toThrow(/finite/);
    expect(eventTimeShiftRow([large, large], [small, small])).toEqual([-large, -large]);
  });

  it("rejects missing entries and nonfinite explicit rates before projecting", () => {
    for (const evaluate of [eventTimeShiftRow, eventProjection, transversality]) {
      expect(() => evaluate(new Array<number>(2), [1, 0])).toThrow(RangeError);
    }
    expect(() => eventProjection([1], [1], Number.NaN)).toThrow(RangeError);
  });
});
