/**
 * Parity pins for the simulation port against the canonical Python
 * implementation (pytest: tests/rate_of_closure/test_simulation.py and the
 * pin-generation snippet recorded in the PR). Tight tolerances where the
 * TS code is a formula-for-formula port (pendulum RK4, impact, launch);
 * banded for flight, where scipy RK45 vs fixed-step RK4 differ only by
 * integration error.
 */

import { describe, expect, it } from "vitest";

import {
  BALL_POSITION,
  DEFAULT_IMPACT_CLUB,
  deriveLaunch,
  golfDefaultParams,
  inPlaneGravity,
  runSimulation,
  simulateFlight,
  simulatePendulum,
  solveImpact,
  toFlightFrame,
  type SimulationLaunchTs,
  type SimulationInput,
  type SimulationRunTs,
} from "./simulation";
import {
  ZERO_PLANE_TILTS, clubheadWorldState, effectiveInPlaneGravity, simulateTiltCoupledPendulum,
  tiltCoupledDerivatives, tiltCoupledEnergy, tiltCoupledRk4Step,
  type PendulumState, type PlaneTilts, type TiltCoupledParams, type TiltCoupledState,
} from "./doublePendulum";
import { GRAVITY_M_S2, type Vec3 } from "./impactPhysics";

const MANUAL_INPUT: SimulationInput = {
  sourceKind: "manual",
  clubheadSpeedMph: 113.0,
  omegaDps: [0, 0, 0],
  loftDeg: 10.5,
  impactOffsetToeMm: 0,
  impactOffsetHighMm: 0,
  planeYawDeg: 0,
  planeSideTiltDeg: -45,
  planeForwardTiltDeg: 0,
  impactTimeS: null,
  swingDurationS: 1.5,
};

function requireLaunch(run: SimulationRunTs): SimulationLaunchTs {
  expect(run.impactOutcome.status).toBe("hit");
  expect(run.launch).not.toBeNull();
  if (run.launch === null) throw new Error("Expected a launch-producing hit");
  return run.launch;
}

describe("pendulum parity (Python reference.py pins)", () => {
  it("matches the golf-default derived parameters", () => {
    const p = golfDefaultParams();
    expect(p.lc1).toBeCloseTo(0.3375, 12);
    expect(p.i1).toBeCloseTo(1.2058593750000002, 12);
    expect(p.lc2).toBeCloseTo(0.7557142857142858, 12);
    expect(p.i2).toBeCloseTo(0.24023500000000003, 12);
  });

  it("projects gravity into a -45 deg side-tilted plane like Python", () => {
    const [gx, gy] = inPlaneGravity(0, (-45 * Math.PI) / 180, 0);
    expect(gx).toBeCloseTo(0.0, 12);
    expect(gy).toBeCloseTo(-6.934348715723057, 9);
  });

  it("pins the RK4 state at steps 100 and 500 (dt = 1 ms)", () => {
    const g: [number, number] = [0.0, -6.934348715723057];
    const states = simulatePendulum(
      golfDefaultParams(),
      [-Math.PI / 2, 0, 0, 0],
      g,
      1e-3,
      500,
    );
    const s100 = states[100];
    expect(s100[0]).toBeCloseTo(-1.500595794495213, 9);
    expect(s100[1]).toBeCloseTo(-0.08686334675252501, 9);
    expect(s100[2]).toBeCloseTo(1.3853526740573519, 9);
    expect(s100[3]).toBeCloseTo(-1.6717820546064868, 9);
    const s500 = states[500];
    expect(s500[0]).toBeCloseTo(-0.14330846248913331, 8);
    expect(s500[1]).toBeCloseTo(-1.0243002763264488, 8);
    expect(s500[2]).toBeCloseTo(4.3312528971086515, 8);
    expect(s500[3]).toBeCloseTo(-0.06751810436510605, 8);
  });
});

describe("impact + launch parity (Python impact/models.py pins)", () => {
  const delivery = {
    clubheadSpeedMps: 50.51552,
    clubPathDeg: 2.0,
    faceAngleDeg: 0.0,
    attackAngleDeg: -1.5,
    dynamicLoftDeg: 10.5,
    impactOffsetToeMm: 0,
    impactOffsetHighMm: 0,
  };
  const impact = solveImpact(delivery);

  it("keeps the explicit default club identical to the legacy implicit default", () => {
    const explicit = solveImpact({ ...delivery, club: DEFAULT_IMPACT_CLUB });
    expect(explicit.ballVelocity).toEqual(impact.ballVelocity);
    expect(explicit.ballAngularVelocity).toEqual(impact.ballAngularVelocity);
  });

  it("independently uses selected head mass and MOI in the impact impulse", () => {
    const offCenter = { ...delivery, impactOffsetToeMm: 20 };
    const baseline = solveImpact({
      ...offCenter,
      club: { headMassKg: 0.2, moiAboutShaftKgM2: 4.5e-4 },
    });
    const heavier = solveImpact({
      ...offCenter,
      club: { headMassKg: 0.35, moiAboutShaftKgM2: 4.5e-4 },
    });
    const higherMoi = solveImpact({
      ...offCenter,
      club: { headMassKg: 0.2, moiAboutShaftKgM2: 1.2e-3 },
    });
    expect(Math.hypot(...heavier.ballVelocity)).toBeGreaterThan(
      Math.hypot(...baseline.ballVelocity),
    );
    expect(Math.hypot(...higherMoi.ballVelocity)).toBeGreaterThan(
      Math.hypot(...baseline.ballVelocity),
    );
  });

  it("pins the post-impact ball velocity", () => {
    expect(impact.ballVelocity[0]).toBeCloseTo(72.26017152461, 8);
    expect(impact.ballVelocity[1]).toBeCloseTo(13.392631176960073, 8);
    expect(impact.ballVelocity[2]).toBeCloseTo(0.0, 10);
  });

  it("pins the friction-spin vector (t x n axis, 2/7 cap)", () => {
    expect(impact.ballAngularVelocity[0]).toBeCloseTo(-10.752451814588115, 7);
    expect(impact.ballAngularVelocity[1]).toBeCloseTo(58.015038431649145, 7);
    expect(impact.ballAngularVelocity[2]).toBeCloseTo(351.43999531631596, 6);
  });

  it("pins the derived launch conditions", () => {
    const launch = deriveLaunch(
      toFlightFrame(impact.ballVelocity),
      toFlightFrame(impact.ballAngularVelocity),
    );
    expect(launch.ballSpeedMps).toBeCloseTo(73.49078145324175, 8);
    expect((launch.launchAngleRad * 180) / Math.PI).toBeCloseTo(10.5, 8);
    expect(launch.spinRpm).toBeCloseTo(3402.9736730363547, 6);
    expect(launch.spinAxis[0]).toBeCloseTo(-0.030173125408675523, 8);
    expect(launch.spinAxis[1]).toBeCloseTo(-0.9861976817154181, 8);
    expect(launch.spinAxis[2]).toBeCloseTo(0.16279961634539392, 8);
  });

  it("bands the Waterloo/Penner flight vs scipy RK45 (Python pins)", () => {
    const launch = deriveLaunch(
      toFlightFrame(impact.ballVelocity),
      toFlightFrame(impact.ballAngularVelocity),
    );
    const flight = simulateFlight(launch);
    // Python (solve_ivp RK45): carry 239.468 m, max height 26.193 m,
    // flight time 6.054 s, landing angle 33.885 deg, lateral 14.624 m.
    expect(flight.carryM).toBeGreaterThan(239.468 * 0.99);
    expect(flight.carryM).toBeLessThan(239.468 * 1.01);
    expect(flight.maxHeightM).toBeGreaterThan(26.193 * 0.98);
    expect(flight.maxHeightM).toBeLessThan(26.193 * 1.02);
    expect(flight.flightTimeS).toBeGreaterThan(6.054 * 0.99);
    expect(flight.flightTimeS).toBeLessThan(6.054 * 1.01);
    expect(flight.landingAngleDeg).toBeGreaterThan(33.885 - 1.0);
    expect(flight.landingAngleDeg).toBeLessThan(33.885 + 1.0);
  });
});

describe("retained rigid-head orientation", () => {
  it("keeps the manual head square at the inspection-window midpoint", () => {
    const run = runSimulation({
      ...MANUAL_INPUT,
      omegaDps: [0, 0, 900],
      impactTimeS: 0.03,
    });

    expect(run.swing[30].t).toBe(0.03);
    expect(run.swing[30].rotation).toEqual([
      [1, 0, 0],
      [0, 1, 0],
      [0, 0, 1],
    ]);
    expect(run.swing[20].rotation[0][0]).toBeCloseTo(Math.cos(-Math.PI / 20), 12);
    expect(run.swing[20].rotation[1][0]).toBeCloseTo(Math.sin(-Math.PI / 20), 12);
  });

  it("retains a proper articulated head rotation", () => {
    const run = runSimulation({
      ...MANUAL_INPUT,
      sourceKind: "double_pendulum",
      swingDurationS: 0.05,
    });
    const rotation = run.swing[20].rotation;
    const determinant =
      rotation[0][0] * (rotation[1][1] * rotation[2][2] - rotation[1][2] * rotation[2][1])
      - rotation[0][1] * (rotation[1][0] * rotation[2][2] - rotation[1][2] * rotation[2][0])
      + rotation[0][2] * (rotation[1][0] * rotation[2][1] - rotation[1][1] * rotation[2][0]);
    expect(determinant).toBeCloseTo(1, 12);
  });
});

describe("session orchestration", () => {
  it("uses the midpoint of a constant-speed plateau for automatic inspection", () => {
    expect(runSimulation(MANUAL_INPUT).impactTimeS).toBeCloseTo(0.03, 12);
  });

  it("uses configured ball elevation for alignment, flight, and contact classification", () => {
    const teeHeightM = 0.0381;
    const inspection = runSimulation({
      ...MANUAL_INPUT,
      ballSetup: { supportMode: "tee", teeHeightM },
    });
    expect(inspection.ballPositionM[1]).toBeCloseTo(BALL_POSITION[1] + teeHeightM, 12);
    expect(inspection.flight[0].position[1]).toBeCloseTo(inspection.ballPositionM[1], 12);
    const impactSample = inspection.swing.find(
      (sample) => sample.t === inspection.impactTimeS,
    );
    expect(impactSample?.position[1]).toBeCloseTo(inspection.ballPositionM[1], 12);

    const fixed = runSimulation({
      ...MANUAL_INPUT,
      contactMode: "fixed_ball_contact",
      ballSetup: { supportMode: "tee", teeHeightM },
    });
    expect(fixed.impactOutcome.status).toBe("miss");
    expect(fixed.launch).toBeNull();
    expect(fixed.flight).toEqual([]);
  });

  it("propagates selected club properties into launch results", () => {
    const offCenter = { ...MANUAL_INPUT, impactOffsetToeMm: 20 };
    const light = runSimulation({
      ...offCenter,
      club: { headMassKg: 0.15, moiAboutShaftKgM2: 2.0e-4 },
    });
    const heavy = runSimulation({
      ...offCenter,
      club: { headMassKg: 0.35, moiAboutShaftKgM2: 1.2e-3 },
    });
    const lightLaunch = requireLaunch(light);
    const heavyLaunch = requireLaunch(heavy);
    expect(heavyLaunch.ballSpeedMph).toBeGreaterThan(lightLaunch.ballSpeedMph);
    expect(heavyLaunch.carryM).toBeGreaterThan(lightLaunch.carryM);
  });

  it("exports ball-aligned double-pendulum joints ending at the clubhead", () => {
    const run = runSimulation({ ...MANUAL_INPUT, sourceKind: "double_pendulum" });
    expect(run.sourceKind).toBe("double_pendulum");
    expect(run.swing[0].joints).toHaveLength(3);
    for (const sample of [run.swing[0], run.swing[500], run.swing[run.swing.length - 1]]) {
      const tip = sample.joints[sample.joints.length - 1];
      expect(tip[0]).toBeCloseTo(sample.position[0], 10);
      expect(tip[1]).toBeCloseTo(sample.position[1], 10);
      expect(tip[2]).toBeCloseTo(sample.position[2], 10);
    }
  });

  it("exports a four-point triple-pendulum skeleton", () => {
    const run = runSimulation({ ...MANUAL_INPUT, sourceKind: "triple_pendulum" });
    expect(run.swing[0].joints).toHaveLength(4);
    const sample = run.swing[500];
    const tip = sample.joints[sample.joints.length - 1];
    expect(tip[0]).toBeCloseTo(sample.position[0], 10);
    expect(tip[1]).toBeCloseTo(sample.position[1], 10);
    expect(tip[2]).toBeCloseTo(sample.position[2], 10);
  });

  it("manual run produces plausible driver numbers (Python band)", () => {
    const run = runSimulation(MANUAL_INPUT);
    const launch = requireLaunch(run);
    expect(launch.ballSpeedMph).toBeGreaterThan(130);
    expect(launch.ballSpeedMph).toBeLessThan(185);
    expect(launch.launchAngleDeg).toBeGreaterThan(5);
    expect(launch.launchAngleDeg).toBeLessThan(20);
    expect(launch.spinRpm).toBeGreaterThan(1000);
    expect(launch.spinRpm).toBeLessThan(5000);
    expect(launch.carryM).toBeGreaterThan(150);
    expect(launch.carryM).toBeLessThan(320);
  });

  it("scrubbing tau makes the clubhead meet the fixed ball", () => {
    for (const tau of [0.01, 0.03, 0.045]) {
      const run = runSimulation({ ...MANUAL_INPUT, impactTimeS: tau });
      expect(run.impactTimeS).not.toBeNull();
      expect(run.impactTimeS).toBeCloseTo(tau, 9);
      const index = run.swing.findIndex(
        (sample) => Math.abs(sample.t - tau) < 5e-4,
      );
      const position = run.swing[index].position;
      expect(position[0]).toBeCloseTo(BALL_POSITION[0], 6);
      expect(position[1]).toBeCloseTo(BALL_POSITION[1], 6);
      expect(position[2]).toBeCloseTo(BALL_POSITION[2], 6);
    }
  });

  it("double-pendulum run swings toward the target and launches the ball", () => {
    const run = runSimulation({
      ...MANUAL_INPUT,
      sourceKind: "double_pendulum",
    });
    const launch = requireLaunch(run);
    expect(launch.ballSpeedMph).toBeGreaterThan(0);
    expect(launch.carryM).toBeGreaterThan(0);
    expect(run.flight.length).toBeGreaterThan(2);
    expect(run.impactTimeS).not.toBeNull();
    expect(run.totalDurationS).toBeGreaterThan(run.impactTimeS ?? Infinity);
  });

  it("retains an unaligned swing and honest empty phases when the club misses", () => {
    const run = runSimulation({
      ...MANUAL_INPUT,
      sourceKind: "double_pendulum",
      swingDurationS: 0.05,
      contactMode: "fixed_ball_contact",
    });
    expect(run.impactOutcome.status).toBe("miss");
    expect(run.impactOutcome.contactMarginM).toBeLessThan(0);
    expect(run.impactOutcome.geometryLimitations).toContain("clubhead mesh");
    expect(run.impactTimeS).toBeNull();
    expect(run.launch).toBeNull();
    expect(run.flight).toEqual([]);
    expect(run.totalDurationS).toBeCloseTo(0.05, 9);
    expect(run.swing[0].position).toEqual(
      run.swing[0].joints[run.swing[0].joints.length - 1],
    );
  });

  it("detects a fixed-ball manual contact without translating its path", () => {
    const run = runSimulation({
      ...MANUAL_INPUT,
      contactMode: "fixed_ball_contact",
    });
    expect(run.impactOutcome.status).toBe("hit");
    expect(run.swing[0].position[1]).toBe(0);
    expect(run.swing[0].position[1]).not.toBe(BALL_POSITION[1]);
    expect(run.impactOutcome.closestApproachM).toBeCloseTo(BALL_POSITION[1], 12);
  });

  it("flight starts at the ball position (app frame)", () => {
    const run = runSimulation(MANUAL_INPUT);
    expect(run.flight[0].position[0]).toBeCloseTo(BALL_POSITION[0], 9);
    expect(run.flight[0].position[1]).toBeCloseTo(BALL_POSITION[1], 9);
    expect(run.flight[0].position[2]).toBeCloseTo(BALL_POSITION[2], 9);
  });
});

describe("tilt-coupled double pendulum invariants (Panel th_bba5775c13e7)", () => {
  const RAD = Math.PI / 180;
  const tiltFromDeg = (yaw: number, side: number, forward: number): PlaneTilts => ({
    yawRad: yaw * RAD, sideTiltRad: side * RAD, forwardTiltRad: forward * RAD,
  });
  const conservative = (rollInertia = 0.05, rollDamping = 0): TiltCoupledParams => ({
    ...golfDefaultParams(), d1: 0, d2: 0, rollInertia, rollDamping,
  });
  const stateOf = (p: PendulumState, roll = 0, rollRate = 0): TiltCoupledState =>
    [p[0], p[1], roll, p[2], p[3], rollRate];
  const planar = (s: TiltCoupledState): PendulumState => [s[0], s[1], s[3], s[4]];
  const close = (actual: readonly number[], expected: readonly number[], digits: number): void =>
    actual.forEach((value, index) => expect(value).toBeCloseTo(expected[index], digits));

  it("conserves energy at zero tilt and zero torque, including roll kinetic energy", () => {
    const params = conservative();
    const gravity = effectiveInPlaneGravity(ZERO_PLANE_TILTS);
    const initial: TiltCoupledState = [-Math.PI / 2, 0.3, 0.15, 0, 0, 1.4];
    const samples = simulateTiltCoupledPendulum(params, initial, 1e-3, 1500);
    const initialEnergy = tiltCoupledEnergy(params, initial, gravity);
    const scale = Math.max(1, Math.abs(initialEnergy));
    for (const sample of samples) {
      expect(Math.abs(tiltCoupledEnergy(params, sample, gravity) - initialEnergy) / scale)
        .toBeLessThan(1e-8);
    }
  });

  it("matches the existing tilt gravity projection", () => {
    for (const config of [
      tiltFromDeg(0, 0, 0), tiltFromDeg(0, -45, 0),
      tiltFromDeg(35, -45, 18), tiltFromDeg(-70, 22, -12),
    ]) {
      const expected = inPlaneGravity(config.yawRad, config.sideTiltRad, config.forwardTiltRad, GRAVITY_M_S2);
      close(effectiveInPlaneGravity(config), expected, 12);
    }
  });

  it("preserves speed and in-plane motion under pure vertical yaw", () => {
    const params: TiltCoupledParams = { ...golfDefaultParams(), rollInertia: 0.05, rollDamping: 0.02 };
    const baseTilts = tiltFromDeg(0, -45, 14);
    const yawRad = 32 * RAD;
    const yawedTilts = { ...baseTilts, yawRad };
    const initial: TiltCoupledState = [-Math.PI / 2, 0.15, 0.1, 0, 0, 0.8];
    const steps = 700;
    const dt = 1e-3;
    const baseline = simulateTiltCoupledPendulum(params, initial, dt, steps, { tilts: baseTilts });
    const yawed = simulateTiltCoupledPendulum(params, initial, dt, steps, { tilts: yawedTilts });
    const cosine = Math.cos(yawRad);
    const sine = Math.sin(yawRad);
    let lastSpeed = 0;
    for (let index = 0; index <= steps; index += 1) {
      close(yawed[index], baseline[index], 11);
      const baseHead = clubheadWorldState(params, baseline[index], baseTilts);
      const yawedHead = clubheadWorldState(params, yawed[index], yawedTilts);
      lastSpeed = baseHead.speedMps;
      expect(yawedHead.speedMps).toBeCloseTo(baseHead.speedMps, 10);
      close(yawedHead.velocity, [
        baseHead.velocity[0] * cosine + baseHead.velocity[2] * sine,
        baseHead.velocity[1],
        -baseHead.velocity[0] * sine + baseHead.velocity[2] * cosine,
      ], 10);
    }
    expect(lastSpeed).toBeGreaterThan(0.5);
  });

  it("reproduces the baseline double pendulum when hub acceleration is zero", () => {
    const baseParams = golfDefaultParams();
    const params: TiltCoupledParams = { ...baseParams, rollInertia: 0.05, rollDamping: 0.03 };
    const initialPlanar: PendulumState = [-Math.PI / 2, 0, 0, 0];
    const dt = 1e-3;
    const steps = 500;
    for (const config of [tiltFromDeg(0, -45, 0), tiltFromDeg(25, -45, 12), tiltFromDeg(0, 0, 0)]) {
      const gravity = inPlaneGravity(config.yawRad, config.sideTiltRad, config.forwardTiltRad, GRAVITY_M_S2);
      const expected = simulatePendulum(baseParams, initialPlanar, gravity, dt, steps);
      const actual = simulateTiltCoupledPendulum(
        params, stateOf(initialPlanar, 0.2, 1.1), dt, steps,
        { tilts: config, hubAccelerationAt: () => [0, 0, 0] },
      );
      for (let index = 0; index <= steps; index += 1) {
        close(planar(actual[index]), expected[index], 12);
      }
    }
    const config = tiltFromDeg(12, -40, 18);
    const gravity = inPlaneGravity(config.yawRad, config.sideTiltRad, config.forwardTiltRad, GRAVITY_M_S2);
    const initial: TiltCoupledState = [-Math.PI / 2, 0.1, 0, 0.2, -0.1, 0];
    const step = tiltCoupledRk4Step(params, initial, 0, 1e-3, { tilts: config });
    close(planar(step), simulatePendulum(baseParams, planar(initial), gravity, 1e-3, 1)[1], 12);
  });

  it("hooks hub acceleration through R^T(g - r0'') with time-varying RK4 stages", () => {
    const down: Vec3 = [0, -GRAVITY_M_S2, 0];
    close(effectiveInPlaneGravity(ZERO_PLANE_TILTS, down), [0, 0], 12);
    close(effectiveInPlaneGravity(ZERO_PLANE_TILTS, [0, GRAVITY_M_S2, 0]), [0, -2 * GRAVITY_M_S2], 11);
    close(effectiveInPlaneGravity(ZERO_PLANE_TILTS, [2.5, 0, 0]), [-2.5, -GRAVITY_M_S2], 11);
    const rest: TiltCoupledState = [0, 0, 0, 0, 0, 0];
    expect(tiltCoupledRk4Step(conservative(), rest, 0, 1e-3, { hubAccelerationAt: () => down })).toEqual(rest);
    const baseParams = golfDefaultParams();
    const params: TiltCoupledParams = { ...baseParams, rollInertia: 0.05, rollDamping: 0.02 };
    const config = tiltFromDeg(20, -45, 15);
    const hubAcceleration: Vec3 = [2.5, -1, 0.75];
    const initialPlanar: PendulumState = [-Math.PI / 2, 0.1, 0, 0];
    const dt = 1e-3;
    const steps = 300;
    const expected = simulatePendulum(baseParams, initialPlanar, effectiveInPlaneGravity(config, hubAcceleration), dt, steps);
    const actual = simulateTiltCoupledPendulum(
      params, stateOf(initialPlanar), dt, steps,
      { tilts: config, hubAccelerationAt: () => hubAcceleration },
    );
    for (let index = 0; index <= steps; index += 1) close(planar(actual[index]), expected[index], 12);
    const times: number[] = [];
    simulateTiltCoupledPendulum(conservative(), [-Math.PI / 2, 0, 0, 0, 0, 0], 0.01, 2, {
      hubAccelerationAt: (timeS) => { times.push(timeS); return [2 * timeS, 0, 0]; },
    });
    expect(times.length).toBe(8);
    close(times.slice(0, 4), [0, 0.005, 0.005, 0.01], 12);
  });

  it("integrates axial roll torque/damping independently and enforces contracts", () => {
    const params = conservative();
    const initial: TiltCoupledState = [-Math.PI / 2, 0, 0.1, 0, 0, 0];
    const dt = 1e-3;
    const steps = 200;
    const rollTorque = 0.2;
    const driven = simulateTiltCoupledPendulum(params, initial, dt, steps, { torqueAt: () => [0, 0, rollTorque] });
    const passive = simulateTiltCoupledPendulum(params, initial, dt, steps);
    const timeS = steps * dt;
    expect(driven[steps][2]).toBeCloseTo(0.1 + 0.5 * (rollTorque / params.rollInertia) * timeS ** 2, 10);
    expect(driven[steps][5]).toBeCloseTo((rollTorque / params.rollInertia) * timeS, 10);
    for (let index = 0; index <= steps; index += 1) close(planar(driven[index]), planar(passive[index]), 12);
    const damped: TiltCoupledParams = { ...params, rollDamping: 0.2 };
    expect(tiltCoupledDerivatives(damped, [0, 0, 0, 0, 0, 3], [0, -GRAVITY_M_S2])[5]).toBeCloseTo(-12, 12);
    expect(() => tiltCoupledDerivatives({ ...params, rollInertia: 0 }, initial, [0, -GRAVITY_M_S2])).toThrow(/rollInertia/);
    expect(() => tiltCoupledDerivatives({ ...params, rollDamping: -0.1 }, initial, [0, -GRAVITY_M_S2])).toThrow(/rollDamping/);
    expect(() => effectiveInPlaneGravity({ ...ZERO_PLANE_TILTS, yawRad: Number.NaN })).toThrow();
    expect(() => effectiveInPlaneGravity(ZERO_PLANE_TILTS, [0, Number.NaN, 0])).toThrow();
    expect(() => tiltCoupledDerivatives(params, [0, 0, 0, 0, 0, Number.NaN], [0, -9.8])).toThrow();
    expect(() => simulateTiltCoupledPendulum(params, initial, 0, 1)).toThrow();
    expect(() => simulateTiltCoupledPendulum(params, initial, 1e-3, 1, { torqueAt: () => [0, Number.NaN, 0] })).toThrow();
  });
});
