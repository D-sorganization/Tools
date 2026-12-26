/**
 * TypeScript parity for the Screw Axis Lab replay fixture (#6393, partial).
 *
 * The same frozen `screw_axis_replay_v1.json` that the Python test
 * `tests/rate_of_closure/test_screw_axis_lab_replay_6393.py` replays through
 * the reference kernel must also be reproducible by the web mirror. The
 * tolerance comes from the fixture itself, so both languages answer to one
 * artifact before the v1 Lab panel (deferred pending visual acceptance)
 * consumes either.
 */
import { describe, expect, it } from "vitest";

import replayFixture from "./__fixtures__/screw_axis_replay_v1.json";
import type { Vec3 } from "./screwAnalysis";
import {
  analyzeComTwistChecked,
  type ComTwistResultTs,
  type ScrewThresholdConfigTs,
} from "./screwAxisKernel";
import { fixedScrewPointPath, frozenScrewReplay } from "./screwAxisReplay";

const ATOL = replayFixture.tolerance.absolute;
const RAW_THRESHOLDS = replayFixture.thresholds;
const THRESHOLDS: ScrewThresholdConfigTs = {
  lengthScaleM: RAW_THRESHOLDS.length_scale_m,
  epsOmegaAbs: RAW_THRESHOLDS.eps_omega_abs,
  epsVAbs: RAW_THRESHOLDS.eps_v_abs,
  epsRel: RAW_THRESHOLDS.eps_rel,
};

interface ReplayCase {
  id: string;
  omega_rad_s: Vec3;
  v_cm_m_s: Vec3;
  tracer_radius_m: number;
  angles_rad: number[];
  expected: Record<string, unknown>;
}
const cases = replayFixture.cases as unknown as ReplayCase[];

/** Map the TS record onto the fixture's canonical snake_case field names. */
function fixtureShape(record: ReturnType<typeof frozenScrewReplay>): Record<string, unknown> {
  return {
    kind: record.kind,
    reference_label: record.referenceLabel,
    pitch_m_per_rad: record.pitchMPerRad,
    lead_m_per_turn: record.leadMPerTurn,
    pitch_unit: record.pitchUnit,
    lead_unit: record.leadUnit,
    axis_hat: record.axisHat,
    offset_from_com_m: record.offsetFromComM,
    offset_d_m: record.offsetDM,
    v_parallel_m_s: record.vParallelMps,
    axis_translation_v_perp_m_s: record.axisTranslationVPerpMps,
    fixed_axode: record.fixedAxode,
    moving_axode: record.movingAxode,
    moving_axode_radius_m: record.movingAxodeRadiusM,
    body_point_curve: record.bodyPointCurve,
    path_positions_m: record.pathPositionsM,
  };
}

function close(actual: unknown, expected: unknown, where: string): void {
  if (Array.isArray(expected)) {
    const values = actual as unknown[];
    expect(values, where).toHaveLength(expected.length);
    expected.forEach((item, index) => close(values[index], item, `${where}[${index}]`));
    return;
  }
  if (expected === null) {
    expect(actual, where).toBeNull();
    return;
  }
  if (typeof expected === "number") {
    expect(Math.abs((actual as number) - expected), where).toBeLessThanOrEqual(ATOL);
    return;
  }
  expect(actual, where).toBe(expected);
}

describe("screw axis lab replay (pointwise twist -> frozen path + readout)", () => {
  it("replays the frozen fixture within tolerance", () => {
    for (const testCase of cases) {
      const record = fixtureShape(
        frozenScrewReplay(
          testCase.omega_rad_s,
          testCase.v_cm_m_s,
          testCase.tracer_radius_m,
          testCase.angles_rad,
          THRESHOLDS,
        ),
      );
      for (const key of Object.keys(testCase.expected)) {
        close(record[key], testCase.expected[key], `${testCase.id}.${key}`);
      }
    }
  });

  it("carries a swept path only for screw kinds", () => {
    for (const testCase of cases) {
      const record = frozenScrewReplay(
        testCase.omega_rad_s,
        testCase.v_cm_m_s,
        testCase.tracer_radius_m,
        testCase.angles_rad,
        THRESHOLDS,
      );
      if (record.kind === "screw") {
        expect(record.pathPositionsM, testCase.id).toHaveLength(testCase.angles_rad.length);
      } else {
        expect(record.pathPositionsM, testCase.id).toBeNull();
      }
    }
  });

  it("keeps the panel alpha end points in every frozen screw case", () => {
    const screws = cases.filter((testCase) => testCase.expected.kind === "screw");
    expect(screws.length).toBeGreaterThan(0);
    for (const testCase of screws) {
      expect(Math.abs(testCase.angles_rad[0])).toBeLessThanOrEqual(1e-15);
      expect(testCase.angles_rad.some((a) => Math.abs(a - Math.PI / 2) <= 1e-12)).toBe(true);
      expect(testCase.angles_rad[testCase.angles_rad.length - 1]).toBeGreaterThan(
        testCase.angles_rad[0],
      );
    }
  });

  it("refuses bad tracer radii and angles fail-closed", () => {
    const base = cases[0];
    const replay = (radius: unknown, angles: readonly number[]) =>
      frozenScrewReplay(base.omega_rad_s, base.v_cm_m_s, radius as number, angles, THRESHOLDS);
    expect(() => replay(true, base.angles_rad)).toThrow(RangeError);
    expect(() => replay(Number.NaN, base.angles_rad)).toThrow(RangeError);
    expect(() => replay(Number.POSITIVE_INFINITY, base.angles_rad)).toThrow(RangeError);
    expect(() => replay(-1e-3, base.angles_rad)).toThrow(RangeError);
    expect(() => replay(base.tracer_radius_m, [Number.NaN])).toThrow(RangeError);
    expect(() => replay(base.tracer_radius_m, ["0.1" as unknown as number])).toThrow(RangeError);
  });

  it("refuses bad inputs on kinds that carry no path", () => {
    // A non-screw kind never reaches `fixedScrewPointPath`, so only the wiring's
    // own validation can refuse these: this is the case that pins it.
    for (const kind of ["pure-translation", "at-rest"]) {
      const base = cases.find((testCase) => testCase.expected.kind === kind);
      expect(base, kind).toBeDefined();
      const noPath = base as ReplayCase;
      const replay = (radius: unknown, angles: readonly number[]) =>
        frozenScrewReplay(noPath.omega_rad_s, noPath.v_cm_m_s, radius as number, angles, THRESHOLDS);
      expect(() => replay(true, noPath.angles_rad), `${kind} bool radius`).toThrow(RangeError);
      expect(() => replay(Number.NaN, noPath.angles_rad), `${kind} NaN radius`).toThrow(RangeError);
      expect(() => replay(-1e-3, noPath.angles_rad), `${kind} negative radius`).toThrow(RangeError);
      expect(
        () => replay(noPath.tracer_radius_m, [Number.NaN]),
        `${kind} NaN angle`,
      ).toThrow(RangeError);
      expect(
        () => replay(noPath.tracer_radius_m, ["0.1" as unknown as number]),
        `${kind} string angle`,
      ).toThrow(RangeError);
      // Control: the unmutated case still replays with a null path.
      expect(replay(noPath.tracer_radius_m, noPath.angles_rad).pathPositionsM, kind).toBeNull();
    }
  });

  it("refuses a caller-built twist whose direction is not unit length", () => {
    // `fixedScrewPointPath` is exported and takes any caller-built twist, so it
    // must refuse a non-unit axis exactly as `_unit_perpendicular` does instead of
    // dividing by a zero norm (NaN) or silently renormalising the radius basis
    // while the rise term keeps the raw axis.
    const screw = cases.find((testCase) => testCase.expected.kind === "screw");
    expect(screw).toBeDefined();
    const twist = analyzeComTwistChecked(
      (screw as ReplayCase).omega_rad_s,
      (screw as ReplayCase).v_cm_m_s,
      THRESHOLDS,
    );
    const forged = (axisHat: Vec3): ComTwistResultTs => ({ ...twist, axisHat });
    const angles = [0, 0.1, Math.PI / 2];

    expect(() => fixedScrewPointPath(forged([0, 0, 0]), 0.1, angles)).toThrow(RangeError);
    expect(() => fixedScrewPointPath(forged([0, 0, 0]), 0, angles)).toThrow(RangeError);
    expect(() => fixedScrewPointPath(forged([2, 0, 0]), 0.1, angles)).toThrow(RangeError);
    expect(() => fixedScrewPointPath(forged([0, 0, 0.999999]), 0.1, angles)).toThrow(RangeError);
    expect(() =>
      fixedScrewPointPath(forged([Number.NaN, 0, 0]), 0.1, angles),
    ).toThrow(RangeError);

    // Control: the same construction on the unit axis is unchanged.
    const path = fixedScrewPointPath(twist, 0.1, angles);
    expect(path).toHaveLength(angles.length);
    for (const point of path) {
      for (const value of point) expect(Number.isFinite(value)).toBe(true);
    }
  });

  it("refuses to emit a non-finite swept path", () => {
    // Counterpart of Python `_require_finite_outputs`: a unit-axis, finite-
    // component twist may still overflow the helix, and that path must be
    // refused rather than handed to a consumer that will draw it. Without the
    // guard this construction returns [NaN, NaN, Infinity] positions.
    const screw = cases.find((testCase) => testCase.expected.kind === "screw");
    expect(screw).toBeDefined();
    const twist = analyzeComTwistChecked(
      (screw as ReplayCase).omega_rad_s,
      (screw as ReplayCase).v_cm_m_s,
      THRESHOLDS,
    );
    const overflow: ComTwistResultTs = { ...twist, pitchMPerRad: 1e308 };
    expect(() => fixedScrewPointPath(overflow, 1, [1e10])).toThrow(RangeError);

    // Control: the same twist with its own pitch keeps emitting finite helices.
    const finite = fixedScrewPointPath(twist, 1, [1e10]);
    for (const point of finite) {
      for (const value of point) expect(Number.isFinite(value)).toBe(true);
    }
  });
});

it("rejects sparse angle samples before replay, including for translation", () => {
  const angles = Array<number>(2);
  angles[1] = Math.PI;
  const omega: Vec3 = [0, 0, 1];
  const velocity: Vec3 = [1, 0, 0];
  const twist = analyzeComTwistChecked(omega, velocity);
  expect(() => fixedScrewPointPath(twist, 0, angles)).toThrow(RangeError);
  expect(() => frozenScrewReplay([0, 0, 0], velocity, 0, angles)).toThrow(RangeError);
});
