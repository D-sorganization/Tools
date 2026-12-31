import { expect, it } from "vitest";

import { binaryUnits, roundedUnitRatio } from "../model/compensatedGeometry";
import { solveAutoCenterTilt, traceBallisticFlight } from "../model/planeTiltsAutoCenter";

const launch = {
  ballSpeedMps: 65, launchAngleRad: 0.22, azimuthRad: 0, spinRadS: 260, stepS: 0.01,
};

it("accepts only the nearer endpoint when both residuals round to the tolerance", () => {
  const edge = 2 ** -20;
  const flight = traceBallisticFlight({ ...launch, spinAxisTiltRad: edge });
  expect(flight.landed).toBe(true);
  const tolerance = flight.endpoint.yM;
  const target = tolerance * 2 ** -55;
  expect(target).toBeGreaterThan(0);
  expect(tolerance + target).toBe(tolerance);
  const request = { launch, tiltBracketRad: [-edge, edge] as const, residualTolM: tolerance };
  // With a zero target the negative endpoint is exactly on the inclusive boundary.
  expect(solveAutoCenterTilt(request).optimalTiltRad).toBe(-edge);
  expect(solveAutoCenterTilt({ ...request, targetLateralM: target })).toEqual({
    converged: true, optimalTiltRad: edge, lateralDispersionM: tolerance, iterations: 0,
  });
});

it.each([-1, 1])("hits the exact signed quarter tilt in one flight probe (%i)", (sign) => {
  const edge = 5 * 2 ** -45;
  const root = sign * edge / 4;
  const landing = (spinAxisTiltRad: number) => {
    const trace = traceBallisticFlight({ ...launch, spinAxisTiltRad });
    expect(trace.landed).toBe(true);
    return trace.endpoint.yM;
  };
  const target = landing(root);
  // The measured offsets are collinear. Rounding the two secant products
  // separately moves the probe off a representable root.
  expect(Math.sign(target)).toBe(sign);
  expect(landing(-edge)).toBe(-4 * Math.abs(target));
  expect(landing(edge)).toBe(4 * Math.abs(target));
  const result = solveAutoCenterTilt({
    launch, tiltBracketRad: [-edge, edge], targetLateralM: target,
    residualTolM: Number.MIN_VALUE, maxIterations: 1,
  });
  expect(result).toEqual({
    converged: true, optimalTiltRad: root, lateralDispersionM: target, iterations: 1,
  });
});

it.each([-1, 1])("rounds signed halfway probes to the even neighbour (%i)", (sign) => {
  for (const [base, spacing] of [[0, Number.MIN_VALUE], [1, 2 ** -52]]) {
    for (const index of [0, 1, 2, 3]) {
      const low = base + index * spacing;
      const high = low + spacing;
      const sum = binaryUnits(low) + binaryUnits(high);
      const expected = (index % 2 === 0 ? low : high) * sign;
      expect(roundedUnitRatio(BigInt(sign) * sum, 2n)).toBe(expected || 0);
      expect(roundedUnitRatio(sum, BigInt(sign) * 2n)).toBe(expected || 0);
    }
  }
});

it("rejects an undefined quotient or an unrepresentable result", () => {
  expect(() => roundedUnitRatio(1n, 0n)).toThrow(RangeError);
  expect(() => roundedUnitRatio(2n * binaryUnits(Number.MAX_VALUE), 1n)).toThrow(RangeError);
});
