import { describe, expect, it } from "vitest";

import {
  centralDifferenceJacobian,
  eventProjection,
  eventTimeShiftRow,
  transversality,
  wrappedDifference,
} from "./impactMapJacobians";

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

  it.each([
    [2 ** -500, 2 ** -600], [-3 * 2 ** -475, -(2 ** -599)],
  ])("preserves a weak gradient %s at speed %s", (weak, speed) => {
    // Only the first coordinate contributes to g·f, exactly 1 or -2.
    const large = 2 ** 600;
    const shift = eventTimeShiftRow([large, weak], [speed, 0]);
    expect(shift).toEqual([-1 / speed, -weak / (large * speed)]);
  });

  it("recovers a subnormal shift when the scale product overflows", () => {
    // The scale product is 2^1025, while g·f is exactly 2^991.
    const shift = eventTimeShiftRow([2 ** 1023, 2 ** -60, 0], [2 ** -32, 0, 4]);
    expect(shift.slice(0, 2)).toEqual([-(2 ** 32), -(2 ** -1051)]);
  });

  it("retains a weak projection column and the transposed row when g and f swap", () => {
    const gradient = [2 ** 1023, 2 ** -60, 0];
    const flow = [2 ** -32, 0, 4];
    expect(transversality(gradient, flow)).toBe(2 ** -34);
    expect(transversality(flow, gradient)).toBe(2 ** -34);
    // -4 * 2^-60 / 2^991 is representable even though 2^-60 / 2^1023 vanishes.
    expect(eventProjection(gradient, flow)[2][1]).toBe(-(2 ** -1049));
    expect(eventProjection(flow, gradient)[1][2]).toBe(-(2 ** -1049));
  });

  it("retains an explicit event rate when recovering a weak component", () => {
    const large = 2 ** 600;
    const weak = 2 ** -500;
    expect(eventTimeShiftRow([large, weak], [1 / large, 0], -3))
      .toEqual([large / 2, weak / 2]);
  });

  it("rounds once when the actual crossing rate overflows", () => {
    // The weak shift is -5/8 of a subnormal unit, which rounds away from zero.
    const shift = eventTimeShiftRow([2 ** 1023, 5 * 2 ** -52], [4, 0]);
    expect(shift).toEqual([-0.25, -Number.MIN_VALUE]);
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

describe("impact angular finite differences (#6383)", () => {
  const tiny = 2 ** -48;
  const ulp = 2 ** -45; // Distance to the adjacent float at 180 degrees.

  it("keeps small signed angles and both neighbours inside the half-open interval", () => {
    const angles = [tiny, -tiny, 180 - ulp, -180 + ulp];
    expect(wrappedDifference(angles, angles.map(() => 0), angles.map(() => true)))
      .toEqual(angles);
  });

  it("resolves a single ulp across the cut in either direction", () => {
    const plus = [180 - ulp, -180, -180 + ulp, 180];
    const minus = [-180, 180 - ulp, 180, -180 + ulp];
    expect(wrappedDifference(plus, minus, plus.map(() => true)))
      .toEqual([-ulp, ulp, ulp, -ulp]);
  });

  it("maps half turns to -180 and leaves linear and unavailable rows alone", () => {
    expect(wrappedDifference(
      [180, -180, 540, -720, 361, NaN], [0, 0, 0, 0, 0, 0],
      [true, true, true, true, false, true],
    )).toEqual([-180, -180, -180, 0, 361, NaN]);
  });

  it("recovers the unit slope at zero and a negative slope in the same column", () => {
    const jacobian = centralDifferenceJacobian(
      ([angle]) => [angle, -angle, NaN], 1, tiny, [true, true, true],
    );
    expect(jacobian).toEqual([[1], [-1], [NaN]]);
  });

  it.each([Infinity, Number.MIN_VALUE, 3 * Number.MIN_VALUE, Number.MAX_VALUE])(
    "rejects an unrepresentable stencil before calling the model for step %s", (step) => {
      let evaluations = 0;
      const model = (dx: number[]) => { evaluations += 1; return dx; };
      expect(() => centralDifferenceJacobian(model, 1, step, [false])).toThrow(/step/);
      expect(evaluations).toBe(0);
    },
  );
});
