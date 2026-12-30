import { describe, expect, it } from "vitest";

import type { Launch } from "./flight";
import { integrateFlightTrajectory } from "./flightIntegrator";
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

describe("return to the launch plane", () => {
  // Below 0.1 m/s the Waterloo kernel applies only gravity. With sin(angle) = 1/2,
  // the nonzero root of z(t) = vz*t - g*t²/2 is exactly speed/g.
  const returnS = 2 ** -8;
  const launch = {
    ...LAUNCH, ballSpeedMps: GRAVITY_M_S2 * returnS, launchAngleRad: Math.asin(0.5),
    azimuthRad: Math.PI / 4, spinRadS: 0,
  };
  const lateralM = launch.ballSpeedMps * Math.sqrt(3 / 8) * returnS;

  it.each([0.006, 0.003, 0.0003, returnS, returnS + 1e-9])(
    "locates the descending root with a step of %s s", (stepS) => {
      const maxTimeS = Math.ceil(returnS / stepS) * stepS;
      const trace = traceBallisticFlight({ ...launch, stepS, maxTimeS });
      expect(trace.landed).toBe(true);
      expect(trace.endpoint.tS).toBeCloseTo(returnS, 16);
      expect(trace.endpoint.xM).toBeCloseTo(lateralM, 18);
      expect(trace.endpoint.yM).toBeCloseTo(lateralM, 18);
      expect(trace.endpoint.zM).toBe(0);
    },
  );

  it.each([2, 3, 10, 16, 32])("distinguishes the exact return after %i steps", (count) => {
    const stepS = returnS / count;
    const justBefore = returnS - 2 ** -61; // preceding binary64 value at 2⁻⁸ s
    const airborne = traceBallisticFlight({ ...launch, stepS, maxTimeS: justBefore });
    expect(airborne.landed).toBe(false);
    expect(airborne.endpoint.tS).toBe(justBefore);
    expect(airborne.endpoint.zM).toBeGreaterThan(0);
    const landed = traceBallisticFlight({ ...launch, stepS, maxTimeS: returnS });
    expect(landed.landed).toBe(true);
    expect(landed.endpoint.tS).toBe(returnS);
    expect(landed.endpoint.zM).toBe(0);
  });

  it("keeps an airborne horizon just before the return", () => {
    const stepS = returnS - 1e-9;
    const trace = traceBallisticFlight({ ...launch, stepS, maxTimeS: stepS });
    expect(trace.landed).toBe(false);
    expect(trace.endpoint.tS).toBe(stepS);
    expect(trace.endpoint.zM).toBeGreaterThan(0);
  });

  it("rejects a whole flight whose height underflows to zero", () => {
    const stepS = 1e-190;
    expect(() => traceBallisticFlight({
      ...launch, launchAngleRad: stepS, stepS, maxTimeS: stepS,
    })).toThrow(/resolve descending/);
  });

  // Exact binary64 rationals evaluated as t * (speed - g*t) / 2.
  // For 0.007 even the rounded product g*t equals speed before contact.
  it.each([
    { speed: 0.007, spacing: 2 ** -63, height: 7.427012948785785e-23 },
    { speed: 0.03, spacing: 2 ** -61, height: 2.892679420562031e-21 },
  ])("keeps a rounded-down return airborne at $speed m/s", ({ speed, spacing, height }) => {
    const stepS = speed / GRAVITY_M_S2;
    const shot = { ...launch, ballSpeedMps: speed, stepS };
    const airborne = traceBallisticFlight({ ...shot, maxTimeS: stepS });
    expect(airborne.landed).toBe(false);
    expect(airborne.endpoint.zM).toBe(height);
    const contactS = stepS + spacing;
    const landed = traceBallisticFlight({ ...shot, maxTimeS: contactS });
    expect(landed.landed).toBe(true);
    expect(landed.endpoint.tS).toBe(contactS);
    expect(landed.endpoint.zM).toBe(0);
  });

  it("keeps a rounded-up return at the first timestamp after contact", () => {
    const stepS = 0.003 / GRAVITY_M_S2;
    const shot = { ...launch, ballSpeedMps: 0.003, stepS, maxTimeS: stepS };
    const trace = traceBallisticFlight(shot);
    expect(trace.landed).toBe(true);
    expect(trace.endpoint.tS).toBe(stepS);
  });

  it.each([
    [0.007, 1.0404873790601446e-19], [0.003, -3.13533354317436e-20], [0.03, 9.455831546551547e-19],
  ])("preserves vertical speed near the apex and at contact for %s m/s", (ballSpeedMps, vz) => {
    const shot: Launch = { ...launch, ballSpeedMps, spinRpm: 0, spinAxis: [0, -1, 0] };
    const stepS = ballSpeedMps / (2 * GRAVITY_M_S2);
    const apex = integrateFlightTrajectory(shot, { stepS, maxTimeS: stepS }, "risingLaunch");
    expect(apex.state.velocity[2]).toBe(vz);
    const flight = integrateFlightTrajectory(shot, { stepS: 0.01, maxTimeS: 0.01 }, "risingLaunch");
    expect(flight.terminalContact).toBe(true);
    expect(flight.state.velocity[2]).toBe(-flight.trajectory[0].velocity[2]);
  });

  it("refuses to centre on a rounded-down flight time", () => {
    const stepS = 0.03 / GRAVITY_M_S2;
    expect(() => solveAutoCenterTilt({
      launch: { ...launch, azimuthRad: 0, ballSpeedMps: 0.03, stepS, maxTimeS: stepS },
      tiltBracketRad: [-0.5, 0.5],
    })).toThrow(/AUTO_CENTER_NO_LANDING/);
  });

  // The apex is about 20 subnormal units high. Near the root both signs
  // of z round to zero, but the return time is exactly representable.
  const tinyReturnS = 2 ** -535;
  const tinyLaunch = { ...launch, ballSpeedMps: GRAVITY_M_S2 * tinyReturnS };
  const earlyS = tinyReturnS * (1 - 2 ** -10);

  it.each([1, 2, 8])(
    "refuses an unresolved airborne height before the return after %i steps", (steps) => {
      const short = { ...tinyLaunch, stepS: earlyS / steps, maxTimeS: earlyS };
      expect(() => traceBallisticFlight(short)).toThrow(/airborne height/);
    },
  );

  it("cannot auto-centre on a rounded zero before the return", () => {
    expect(() => solveAutoCenterTilt({
      launch: { ...tinyLaunch, stepS: earlyS, maxTimeS: earlyS },
      tiltBracketRad: [-0.5, 0.5],
    })).toThrow(/resolve/);
  });

  it.each([0.375, 0.75, 1, 1 + 2 ** -10, 1.25, 1.75])(
    "preserves the exact return with a step of %s flight times", (factor) => {
      const stepS = tinyReturnS * factor;
      const maxTimeS = Math.ceil(tinyReturnS / stepS) * stepS;
      const trace = traceBallisticFlight({ ...tinyLaunch, stepS, maxTimeS });
      expect(trace.landed).toBe(true);
      expect(trace.endpoint.tS).toBe(tinyReturnS);
      expect(trace.endpoint.zM).toBe(0);
    },
  );

  it("counts contact refinements against the synchronous integration budget", () => {
    const stepS = returnS / 49_999.5;
    expect(() => traceBallisticFlight({
      ...launch, stepS, maxTimeS: stepS * 50_000,
    })).toThrow(/step budget/);
  });

  it("refuses to refine a custom surface or a non-rising launch as a plane return", () => {
    const shot: Launch = { ...launch, spinRpm: 0, spinAxis: [0, -1, 0] };
    const options = { stepS: 0.006, maxTimeS: 0.006 };
    expect(() => integrateFlightTrajectory(
      shot, { ...options, terminalGapM: () => 1 }, "risingLaunch",
    )).toThrow(/risingLaunch/);
    expect(() => integrateFlightTrajectory(
      { ...shot, launchAngleRad: 0 }, options, "risingLaunch",
    )).toThrow(/risingLaunch/);
  });

  it("centres on the landing rather than the launch root", () => {
    const result = solveAutoCenterTilt({
      launch: { ...launch, stepS: 0.006 }, tiltBracketRad: [0, 0.4],
      targetLateralM: lateralM, residualTolM: 1e-16,
    });
    expect(result.iterations).toBe(0);
    expect(result.lateralDispersionM).toBeCloseTo(lateralM, 18);
  });
});

describe("traceBallisticFlight", () => {
  it.each(["stepS", "maxTimeS"])("rejects an explicit null %s from JSON", (field) => {
    const input = { ...LAUNCH, [field]: null };
    expect(() => traceBallisticFlight(input)).toThrow(new RegExp(field));
  });

  it("uses the default flight grid only for omitted or undefined options", () => {
    const implicit = traceBallisticFlight({ ...LAUNCH, stepS: undefined });
    expect(implicit).toEqual(traceBallisticFlight({ ...LAUNCH, stepS: 0.001, maxTimeS: 10 }));
  });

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

  it("never emits an intermediate sample below ground for tiny steps (#6412)", () => {
    // Flat launch, tiny step: the ground-gap offset lets the integrator run a few
    // steps past z = 0, so a sampled step can sit in (-GROUND_SNAP_M, 0).
    const trace = traceBallisticFlight({
      ballSpeedMps: 1, launchAngleRad: 0, azimuthRad: 0, spinRadS: 0, spinAxisTiltRad: 0,
      stepS: 1e-6, maxTimeS: 1e-4,
    });
    expect(trace.points.length).toBeGreaterThan(2);
    trace.points.forEach((point) => {
      expect(point.zM).toBeGreaterThanOrEqual(0);
      expect(Object.is(point.zM, -0)).toBe(false);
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
    ["a flat, spinless launch", { launchAngleRad: 0, azimuthRad: -0, spinRadS: 0 }],
    ["a descending launch", { launchAngleRad: -0.1 }],
  ])("terminates %s at the ground plane instead of tunnelling below it", (_label, override) => {
    const trace = traceBallisticFlight({ ...LAUNCH, ...override });
    expect(trace.landed).toBe(true);
    expect(trace.points.length).toBeGreaterThanOrEqual(2);
    expect(trace.endpoint.tS).toBeLessThan(0.5);
    trace.points.forEach((point, index) => {
      expect(point.zM).toBeGreaterThanOrEqual(0);
      [point.tS, point.xM, point.yM, point.zM].forEach((value) => {
        expect(Number.isFinite(value) && !Object.is(value, -0)).toBe(true);
      });
      if (index > 0) expect(point.tS).toBeGreaterThan(trace.points[index - 1].tS);
    });
    expect(Object.is(trace.endpoint.zM, 0)).toBe(true);
  });

  it("never emits a below-ground sample for any landed trace", () => {
    const trace = traceBallisticFlight({ ...LAUNCH, launchAngleRad: 0.02, spinRadS: 0 });
    expect(trace.landed).toBe(true);
    expect(Math.min(...trace.points.map((point) => point.zM))).toBe(0);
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
  it.each(["targetLateralM", "maxIterations", "residualTolM"])(
    "rejects an explicit null %s even when the default target is an endpoint root",
    (field) => {
      const launch = { ...LAUNCH, azimuthRad: 0 };
      const request = { launch, tiltBracketRad: [0, 0.4] as const, [field]: null };
      expect(() => solveAutoCenterTilt(request)).toThrow(new RegExp(field));
    },
  );

  it.each([-1, 1])("resolves the exact midpoint of a tiny signed bracket (%i)", (sign) => {
    const launch = { ...LAUNCH, azimuthRad: 0 };
    const edge = sign * 2 ** -600;
    const midpoint = edge / 2;
    const target = traceBallisticFlight({ ...launch, spinAxisTiltRad: midpoint });
    const outer = traceBallisticFlight({ ...launch, spinAxisTiltRad: edge });
    expect(target.landed && outer.landed).toBe(true);
    expect(Math.sign(target.endpoint.yM)).toBe(sign);
    expect(outer.endpoint.yM).toBe(2 * target.endpoint.yM);
    // The unscaled secant loses the entire numerator even though the root is normal.
    expect(Math.abs(edge * target.endpoint.yM)).toBe(0);

    const result = solveAutoCenterTilt({
      launch, tiltBracketRad: sign < 0 ? [edge, 0] : [0, edge],
      targetLateralM: target.endpoint.yM, residualTolM: Number.MIN_VALUE, maxIterations: 1,
    });
    expect(result.optimalTiltRad).toBe(midpoint);
    expect(result.lateralDispersionM).toBe(target.endpoint.yM);
    expect(result.iterations).toBe(1);
  });

  it("requires exactly two bracket endpoints even when the first is a root", () => {
    const tiltBracketRad = [0, 0.4, 0.8] as unknown as readonly [number, number];
    expect(() => solveAutoCenterTilt({
      launch: { ...LAUNCH, azimuthRad: 0 }, tiltBracketRad,
    })).toThrow(/tiltBracketRad/);
  });

  it("returns the exact lateral sample when subtraction loses the landing offset", () => {
    const launch = { ...LAUNCH, azimuthRad: 2 ** -100, spinRadS: 0 };
    const landing = traceBallisticFlight(launch);
    expect(landing.landed).toBe(true);
    expect(landing.endpoint.yM).toBeGreaterThan(0);
    const result = solveAutoCenterTilt({
      launch, tiltBracketRad: [0, 0.4], targetLateralM: 2 ** -21,
    });
    expect(result.iterations).toBe(0);
    expect(result.optimalTiltRad).toBe(0);
    expect(result.lateralDispersionM).toBe(landing.endpoint.yM);
  });

  it("rejects a midair endpoint even when its lateral position matches the target exactly", () => {
    const launch = { ...LAUNCH, azimuthRad: 0, maxTimeS: 0.01 };
    const trace = traceBallisticFlight(launch);
    expect(trace.landed).toBe(false);
    expect(trace.endpoint.yM).toBe(0);
    expect(() => solveAutoCenterTilt({ launch, tiltBracketRad: [0, 0.4] }))
      .toThrow(expect.objectContaining({ code: "AUTO_CENTER_NO_LANDING" }));
  });

  it("rejects an airborne interior probe between two landed bracket endpoints", () => {
    const launch = { ...LAUNCH, azimuthRad: 0, maxTimeS: 5 };
    const bracket = [-Math.PI / 2, Math.PI / 2] as const;
    for (const spinAxisTiltRad of bracket) {
      expect(traceBallisticFlight({ ...launch, spinAxisTiltRad }).landed).toBe(true);
    }
    expect(traceBallisticFlight(launch).landed).toBe(false);
    expect(() => solveAutoCenterTilt({ launch, tiltBracketRad: bracket }))
      .toThrow(expect.objectContaining({ code: "AUTO_CENTER_NO_LANDING" }));
  });

  it("distinguishes a rising sample inside the display snap tolerance from contact", () => {
    const launch = { ...LAUNCH, stepS: 1e-11, maxTimeS: 1e-11 };
    const trace = traceBallisticFlight(launch);
    expect(trace.endpoint.tS).toBe(launch.maxTimeS);
    expect(trace.landed).toBe(false);
    expect(trace.endpoint.zM).toBeGreaterThan(0);
  });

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
