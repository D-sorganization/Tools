import { describe, expect, it } from "vitest";

import {
  AutoCenterError,
  solveAutoCenterTilt,
  traceBallisticFlight,
  type BallisticLaunchInput,
} from "./planeTiltsAutoCenter";

const GRAVITY_M_S2 = 9.80665;

const LAUNCH: BallisticLaunchInput = {
  ballSpeedMps: 65,
  launchAngleRad: 0.22,
  azimuthRad: 0.05,
  spinRadS: 260,
  spinAxisTiltRad: 0,
};

describe("traceBallisticFlight", () => {
  it("returns finite, time-ordered samples bounded by launch energy", () => {
    const trace = traceBallisticFlight({ ...LAUNCH, spinAxisTiltRad: 0.05 });
    const reachM = LAUNCH.ballSpeedMps * 10;
    const apexCeilingM = LAUNCH.ballSpeedMps ** 2 / (2 * GRAVITY_M_S2);
    expect(trace.points.length).toBeGreaterThan(10);
    trace.points.forEach((point, index) => {
      expect([point.tS, point.xM, point.yM, point.zM].every(Number.isFinite)).toBe(true);
      expect(Math.abs(point.xM)).toBeLessThanOrEqual(reachM);
      expect(Math.abs(point.yM)).toBeLessThanOrEqual(reachM);
      expect(point.zM).toBeGreaterThanOrEqual(0);
      expect(point.zM).toBeLessThanOrEqual(apexCeilingM);
      if (index > 0) expect(point.tS).toBeGreaterThan(trace.points[index - 1].tS);
    });
  });

  it("lands exactly on the ground plane with a normalized endpoint", () => {
    const trace = traceBallisticFlight(LAUNCH);
    expect(trace.landed).toBe(true);
    expect(Object.is(trace.endpoint.zM, 0)).toBe(true);
    expect(trace.endpoint).toEqual(trace.points[trace.points.length - 1]);
    expect(trace.endpoint.xM).toBeGreaterThan(100);
    expect(trace.endpoint.tS).toBeGreaterThan(0);
  });

  it("curves toward +y for positive spin-axis tilt and is deterministic", () => {
    const straight = traceBallisticFlight({ ...LAUNCH, azimuthRad: 0 });
    const tilted = traceBallisticFlight({ ...LAUNCH, azimuthRad: 0, spinAxisTiltRad: 0.1 });
    expect(Math.abs(straight.endpoint.yM)).toBeLessThan(1e-9);
    expect(tilted.endpoint.yM).toBeGreaterThan(1);
    expect(traceBallisticFlight(LAUNCH)).toEqual(traceBallisticFlight(LAUNCH));
  });

  it.each([
    ["non-finite speed", { ballSpeedMps: Number.NaN }],
    ["zero speed", { ballSpeedMps: 0 }],
    ["speed above 150 m/s", { ballSpeedMps: 151 }],
    ["vertical launch", { launchAngleRad: Math.PI / 2 }],
    ["azimuth beyond pi", { azimuthRad: 4 }],
    ["negative spin", { spinRadS: -1 }],
    ["tilt beyond pi/2", { spinAxisTiltRad: 2 }],
    ["step above 0.05 s", { stepS: 0.06 }],
    ["max time above 30 s", { maxTimeS: 31 }],
  ])("rejects %s", (_label, override) => {
    expect(() => traceBallisticFlight({ ...LAUNCH, ...override })).toThrow(RangeError);
  });
});

describe("solveAutoCenterTilt", () => {
  it("finds the spin-axis tilt that cancels the start line within tolerance", () => {
    const result = solveAutoCenterTilt({ launch: LAUNCH, tiltBracketRad: [-0.4, 0.4] });
    expect(result.converged).toBe(true);
    expect(result.optimalTiltRad).toBeLessThan(0);
    expect(result.optimalTiltRad).toBeGreaterThanOrEqual(-0.4);
    expect(Math.abs(result.lateralDispersionM)).toBeLessThanOrEqual(1e-6);
    expect(result.iterations).toBeGreaterThanOrEqual(1);
    expect(result.iterations).toBeLessThanOrEqual(50);
    const check = traceBallisticFlight({ ...LAUNCH, spinAxisTiltRad: result.optimalTiltRad });
    expect(check.endpoint.yM).toBeCloseTo(result.lateralDispersionM, 12);
  });

  it("hits a non-zero lateral target and is deterministic", () => {
    const request = {
      launch: LAUNCH, tiltBracketRad: [-0.4, 0.4] as const, targetLateralM: 5,
    };
    const result = solveAutoCenterTilt(request);
    expect(Math.abs(result.lateralDispersionM - 5)).toBeLessThanOrEqual(1e-6);
    expect(solveAutoCenterTilt(request)).toEqual(result);
  });

  it("fails closed with AUTO_CENTER_UNBRACKETED when no root lies in the bracket", () => {
    const run = () => solveAutoCenterTilt({ launch: LAUNCH, tiltBracketRad: [0.25, 0.45] });
    expect(run).toThrow(AutoCenterError);
    expect(run).toThrow(expect.objectContaining({ code: "AUTO_CENTER_UNBRACKETED" }));
  });

  it("fails closed with AUTO_CENTER_NOT_CONVERGED when the iteration cap is too small", () => {
    const run = () => solveAutoCenterTilt({
      launch: LAUNCH, tiltBracketRad: [-0.4, 0.4], maxIterations: 1, residualTolM: 1e-9,
    });
    expect(run).toThrow(expect.objectContaining({ code: "AUTO_CENTER_NOT_CONVERGED" }));
  });

  it.each([
    ["bracket outside +/-pi/2", { tiltBracketRad: [-2, 2] as const }],
    ["reversed bracket", { tiltBracketRad: [0.4, -0.4] as const }],
    ["non-integer iterations", { maxIterations: 2.5 }],
    ["iterations above 100", { maxIterations: 101 }],
    ["zero tolerance", { residualTolM: 0 }],
    ["tolerance above 1 mm", { residualTolM: 0.01 }],
    ["non-finite target", { targetLateralM: Number.POSITIVE_INFINITY }],
  ])("rejects %s", (_label, override) => {
    expect(() => solveAutoCenterTilt({
      launch: LAUNCH, tiltBracketRad: [-0.4, 0.4], ...override,
    })).toThrow(RangeError);
  });
});
