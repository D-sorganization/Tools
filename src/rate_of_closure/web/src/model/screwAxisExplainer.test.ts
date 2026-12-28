import { describe, expect, it } from "vitest";

import kernelFixture from "./__fixtures__/screw_axis_kernel_v1.json";
import { analyzeComTwistChecked, analyzeTwistChecked, resolveScrewThresholds } from "./screwAxisKernel";
import {
  AFFINEDRIFT_SCREW_CAVEATS_URL, FOOTBALL_LEAD_MPER_TURN, FOOTBALL_OFFSET_D_M,
  FRISBEE_LEAD_MPER_TURN, SCRIPTED_IDEALISATION_LABEL, SCRIPTED_PRESETS, TRACER_RADIUS_FACTORS,
  finiteHelicalAxis, footballTwist, frisbeeTwist,
  frozenScrewPath, sceneLengthScaleM, tracerPath,
} from "./screwAxisExplainer";
import type { Twist6, Vec3 } from "./screwAnalysis";

// Closed-form fixtures are exact in real arithmetic; float64 round-off on these
// magnitudes leaves four decades of margin at 1e-12.
const EXACT = 1e-12;
const QUARTER_TURN_RAD = Math.PI / 2;
const METRE = { lengthScaleM: 1, epsOmegaAbs: 1e-9, epsVAbs: 1e-9, epsRel: 1e-9 };

// Same tolerance the Python accuracy contract (#6474) uses for the approved
// record, so neither language can drift from the fixture unreported.
const PRESET_RECORD_ATOL = 5e-5;
const presetFixture = (kernelFixture as unknown as {
  presets: Record<"football" | "frisbee", { omega_rad_s: Vec3; v_cm_m_s: Vec3 }>;
}).presets;

const stateOf = (twist: Twist6) => ({
  twist,
  com: analyzeComTwistChecked([twist[0], twist[1], twist[2]], [twist[3], twist[4], twist[5]]),
});

const football = () => stateOf(footballTwist());

const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const scale = (a: Vec3, k: number): Vec3 => [a[0] * k, a[1] * k, a[2] * k];
const cross = (a: Vec3, b: Vec3): Vec3 => [
  a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0],
];
const norm = (a: Vec3): number => Math.hypot(a[0], a[1], a[2]);

const distanceToAxis = (point: Vec3, axisPoint: Vec3, axisHat: Vec3): number => {
  const delta = [point[0] - axisPoint[0], point[1] - axisPoint[1], point[2] - axisPoint[2]];
  const along = delta[0] * axisHat[0] + delta[1] * axisHat[1] + delta[2] * axisHat[2];
  return Math.hypot(delta[0] - along * axisHat[0], delta[1] - along * axisHat[1], delta[2] - along * axisHat[2]);
};

// Same 5e-3 relative band the Python accuracy contract uses for the sampled
// trochoid speed extremes.
const TRACER_SPEED_RTOL = 5e-3;
const SAMPLES = 96;
const PHASE_STEP = (2 * Math.PI) / SAMPLES;

describe("correction 1: the COM offset is an offset, never the axis location", () => {
  it("reports the perpendicular offset from the COM and carries no axis point", () => {
    const { com } = football();
    expect(com.offsetFromComM).toEqual([0, FOOTBALL_OFFSET_D_M, 0]);
    expect(com.offsetDM).toBeCloseTo(0.0443, 12);
    expect(com.referenceLabel).toBe("from the COM");
    expect(Object.keys(com)).not.toContain("axisPointM");
    const alongAxis = com.offsetFromComM[0] * com.axisHat[0]
      + com.offsetFromComM[1] * com.axisHat[1] + com.offsetFromComM[2] * com.axisHat[2];
    expect(Math.abs(alongAxis)).toBeLessThan(EXACT);
  });
});

describe("correction 2: the instantaneous axis and the finite helical axis differ", () => {
  // Adjacent binary64 angle below 2π. The displacement still defines an axis.
  const almostTurn = 2 * Math.PI - 2 ** -50;

  it.each([2 ** -700, 1, 2 ** 700])("keeps an axial displacement on the COM at rate scale %s", (k) => {
    const spin: Vec3 = [3 * k, 4 * k, 0];
    const result = finiteHelicalAxis([...spin, ...spin], almostTurn / (5 * k));
    expect(norm(result.axisPointM)).toBe(0);
    expect(result.pitchMPerRad).toBe(1);
    expect(result.translationAlongAxisM).toBe(almostTurn);
  });

  it.each([QUARTER_TURN_RAD, almostTurn])("retains a one-ulp transverse change at angle %s", (angle) => {
    const step = 2 ** -50; // next representable speed above 4 m/s
    const result = finiteHelicalAxis([3, 4, 0, 3, 4 + step, 0], angle / 5);
    // omega × v = (0, 0, 3*step) exactly, despite rounding in 3*(4+step).
    const half = angle / 2;
    const z = (3 * step / 25) * (half / Math.tan(half));
    expect(Math.abs(result.axisPointM[2] / z - 1)).toBeLessThan(EXACT);
  });

  it("retains pitch and offset when the short interval loses displacement precision", () => {
    const result = finiteHelicalAxis([0, 0, 1, 1, 0, 0.25], Number.MIN_VALUE);
    expect(result.axisPointM).toEqual([0, 1, 0]);
    expect(result.pitchMPerRad).toBe(0.25);
  });

  it("preserves weak axial advance under cancellation in the oblique projection", () => {
    const step = 2 ** -50;
    const result = finiteHelicalAxis([3, 4, 0, 4 + step, -3, 0], 1);
    expect(result.pitchMPerRad).toBe((3 * step) / 25);
    expect(result.translationAlongAxisM).toBe((3 * step) / 5);
  });

  it("does not erase a small axial speed when scaling a large perpendicular speed", () => {
    const result = finiteHelicalAxis([0, 0, 1, 2 ** 1000, 0, 2 ** -100], 1);
    expect(result.pitchMPerRad).toBe(2 ** -100);
  });

  it("keeps zero translation well defined for tiny nonzero spin", () => {
    const result = finiteHelicalAxis([0, 0, Number.MIN_VALUE, 0, 0, 0], 1);
    expect(result.axisHat).toEqual([0, 0, 1]);
    expect(result.pitchMPerRad).toBe(0);
    expect(norm(result.axisPointM)).toBe(0);
  });

  it("scales the cross-axis displacement before halving the smallest rotation", () => {
    const result = finiteHelicalAxis([0, 0, 1, 2 ** 500, 0, 0], Number.MIN_VALUE);
    expect(result.axisPointM[0]).toBe(2 ** -575);
  });

  it("resolves the angle before rounding an oblique subnormal spin to a scalar", () => {
    const tiny = Number.MIN_VALUE;
    const result = finiteHelicalAxis([tiny, tiny, 0, tiny, tiny, 0], 2 ** 1000);
    expect(result.angleRad).toBe(Math.SQRT2 * 2 ** -74);
    expect(result.translationAlongAxisM).toBe(result.angleRad);
  });

  it("preserves the finite rotation when the spin magnitude exceeds binary64", () => {
    const speed = 1.5 * 2 ** 1023;
    const result = finiteHelicalAxis([speed, speed, 0, speed, speed, 0], 2 ** -1023);
    expect(result.angleRad).toBe(Math.hypot(1.5, 1.5));
    expect(result.translationAlongAxisM).toBe(result.angleRad);
    expect(result.pitchMPerRad).toBe(1);
    expect(norm(result.axisPointM)).toBe(0);
  });

  it("retains a representable slide and transverse shift even when pitch rounds to zero", () => {
    const tiny = Number.MIN_VALUE;
    const result = finiteHelicalAxis([0, 0, 4, 2 * tiny, 0, tiny], 1);
    expect(result.translationAlongAxisM).toBe(tiny);
    expect(result.axisPointM[0]).toBe(tiny);
    expect(result.pitchMPerRad).toBe(0);
  });

  it("reconstructs an oblique COM displacement from the reported rotation and slide", () => {
    const interval = 0.25;
    const velocity: Vec3 = [-7, 2, 5];
    const { axisHat, axisPointM: point, angleRad, translationAlongAxisM: slide } =
      finiteHelicalAxis([2, -3, 6, ...velocity], interval);
    const rotated = add(scale(point, Math.cos(angleRad)), scale(cross(axisHat, point), Math.sin(angleRad)));
    const displacement = add(sub(point, rotated), scale(axisHat, slide));
    expect(norm(sub(displacement, scale(velocity, interval)))).toBeLessThan(EXACT);
    expect(Math.abs(point.reduce((sum, value, i) => sum + value * axisHat[i], 0))).toBeLessThan(EXACT);
  });

  it("gives the quarter-turn helical axis its own point, angle and advance", () => {
    const { twist, com } = football();
    const isaPoint = analyzeTwistChecked(twist, [0, 0, 0]).axisPointM as Vec3;
    const fha = finiteHelicalAxis(twist, QUARTER_TURN_RAD);
    expect(isaPoint[1]).toBeCloseTo(0.0443, 12);
    expect(fha.angleRad).toBeCloseTo(QUARTER_TURN_RAD, 15);
    // Exact: q = (d*pi/4, d*pi/4, 0) for a quarter turn about +z.
    expect(fha.axisPointM[0]).toBeCloseTo(0.0347931386385, 12);
    expect(fha.axisPointM[1]).toBeCloseTo(0.0347931386385, 12);
    expect(fha.axisPointM[2]).toBe(0);
    expect(fha.translationAlongAxisM).toBeCloseTo(1.9817 / 4, 12);
    expect(fha.pitchMPerRad).toBeCloseTo(com.pitchMPerRad as number, 12);
    const separation = Math.hypot(...[0, 1, 2].map((axis) => fha.axisPointM[axis] - isaPoint[axis]));
    expect(separation).toBeGreaterThan(0.03);
    expect(Math.hypot(...fha.axisPointM)).toBeCloseTo(0.0492, 4);
  });

  it("refuses a full turn and a pure translation instead of dividing by zero", () => {
    expect(() => finiteHelicalAxis(football().twist, 2 * Math.PI)).toThrow(/full turn/);
    expect(() => finiteHelicalAxis([0, 0, 0, 1, 0, 0], 0.5)).toThrow(/pure translation/);
  });
});

describe("correction 3: a true tracer first, the frozen-screw helix only as a contrast", () => {
  it("holds the tracer radius to the translating axis and the frozen helix to the fixed axis", () => {
    const { com } = football();
    const axisPoint = com.offsetFromComM as Vec3;
    const axisHat = com.axisHat as Vec3;
    const drift = cross(axisPoint, axisHat); // no-slip: the hub travels d per radian
    const d = com.offsetDM;
    for (const factor of TRACER_RADIUS_FACTORS) {
      const radius = factor * d;
      const tracer = tracerPath(com, radius).map((point, index) =>
        distanceToAxis(point, scale(drift, index * PHASE_STEP), axisHat));
      expect(tracer).toHaveLength(SAMPLES);
      expect(Math.max(...tracer) - Math.min(...tracer)).toBeLessThan(EXACT);
      expect(Math.min(...tracer)).toBeCloseTo(radius, 12);
      // The frozen contrast traces the same material point about the fixed
      // axis, so at 1d it sits on the axis and projects to a dot.
      const frozen = frozenScrewPath(com, radius).map((point) => distanceToAxis(point, axisPoint, axisHat));
      expect(Math.max(...frozen) - Math.min(...frozen)).toBeLessThan(EXACT);
      expect(Math.min(...frozen)).toBeCloseTo(Math.abs(d - radius), 12);
    }
  });

  it("matches the prescribed trochoid at every sample and the Python speed extremes", () => {
    const { com } = football();
    const rate = norm(footballTwist().slice(0, 3) as Vec3);
    const axisHat = com.axisHat as Vec3;
    const d = com.offsetDM;
    const axisPoint = com.offsetFromComM as Vec3;
    const driftPerRad = cross(axisPoint, axisHat);
    const start = scale(axisPoint, 1 / d);
    const eccentric = cross(axisHat, start);
    const pitch = com.pitchMPerRad as number;
    // Same dense phase sweep the Python accuracy contract uses for the extremes.
    const PHASES = 4096;
    const START_PHASE = 0.37;
    const speedAt = (phase: number, radius: number): Vec3 => {
      const offset = add(scale(start, radius * Math.cos(phase)), scale(eccentric, radius * Math.sin(phase)));
      return add(scale(cross(axisHat, offset), rate), scale(driftPerRad, rate));
    };
    for (const factor of TRACER_RADIUS_FACTORS) {
      const radius = factor * d;
      const path = tracerPath(com, radius);
      expect(path).toHaveLength(SAMPLES);
      path.forEach((point, index) => {
        const phase = index * PHASE_STEP;
        const orbit = add(scale(start, radius * Math.cos(phase)), scale(eccentric, radius * Math.sin(phase)));
        const expected = add(
          orbit,
          add(scale(driftPerRad, phase), scale(axisHat, pitch * phase)),
        );
        expect(norm(sub(point, expected)), `sample ${index}`).toBeLessThan(EXACT);
      });
      const velocities = Array.from({ length: PHASES }, (_, index) =>
        speedAt(START_PHASE + (2 * Math.PI * index) / PHASES, radius));
      const forward = velocities.map(
        (v) => (v[0] * driftPerRad[0] + v[1] * driftPerRad[1] + v[2] * driftPerRad[2]) / d);
      const atol = TRACER_SPEED_RTOL * rate * Math.max(d, radius);
      expect(Math.abs(Math.min(...velocities.map(norm)) - rate * Math.abs(d - radius))).toBeLessThan(atol);
      expect(Math.abs(Math.min(...forward) - rate * (d - radius))).toBeLessThan(atol);
      if (factor > 1) expect(Math.min(...forward)).toBeLessThan(0); // the prolate runs back
    }
  });

  it("gives the tracer's first point the velocity the entered twist gives it", () => {
    const { twist, com } = football();
    const omega = twist.slice(0, 3) as Vec3;
    const comVelocity = twist.slice(3) as Vec3;
    const rate = norm(omega);
    const axisHat = com.axisHat as Vec3;
    const d = com.offsetDM;
    const drift = cross(com.offsetFromComM as Vec3, axisHat);
    const pitch = com.pitchMPerRad as number;
    // Dense enough that the centred difference of the sampled path is an
    // O(step^2) estimate, still inside the band at the 1d cusp where the
    // entered velocity is exactly zero.
    const samples = 4096;
    const step = (2 * Math.PI) / samples;
    for (const factor of TRACER_RADIUS_FACTORS) {
      const path = tracerPath(com, factor * d, samples);
      const p0 = path[0];
      const entered = add(comVelocity, cross(omega, p0));
      // One turn adds 2*pi of drift and rise, so unwrap the sample before the
      // seam to centre the first difference on p0.
      const before = sub(sub(path[samples - 1], scale(drift, 2 * Math.PI)), scale(axisHat, pitch * 2 * Math.PI));
      const drawn = scale(sub(path[1], before), rate / (2 * step));
      expect(norm(sub(drawn, entered))).toBeLessThan(1e-5 * Math.max(norm(entered), rate * d));
    }
  });

  it("still returns a finite tracer for the two degenerate states", () => {
    const translation = analyzeComTwistChecked([0, 0, 0], [1, 0, 0]);
    const rest = analyzeComTwistChecked([0, 0, 0], [0, 0, 0]);
    expect(tracerPath(translation, 0.02).every((p) => p.every(Number.isFinite))).toBe(true);
    expect(new Set(tracerPath(rest, 0.02).map((p) => p.join(",")))).toEqual(new Set(["0,0,0"]));
  });
});

describe("correction 4: scripted input is labelled scripted", () => {
  it("labels the default twist as a scripted idealisation", () => {
    expect(SCRIPTED_IDEALISATION_LABEL).toMatch(/^Scripted constant-twist idealisation/);
    expect(SCRIPTED_IDEALISATION_LABEL).toMatch(/not a measurement/);
  });

  it("ships the frisbee throw with its own approved lead, pitch and offset", () => {
    const { com } = stateOf(frisbeeTwist());
    expect(FRISBEE_LEAD_MPER_TURN).toBe(0.1109);
    expect(com.kind).toBe("screw");
    expect(Math.abs(com.offsetDM - 0.2018)).toBeLessThan(PRESET_RECORD_ATOL);
    expect(Math.abs((com.pitchMPerRad as number) - 0.0177)).toBeLessThan(PRESET_RECORD_ATOL);
    expect(Math.abs((com.leadMPerTurn as number) - 0.1109)).toBeLessThan(PRESET_RECORD_ATOL);
    // A copied football offset would satisfy the record alone, so the two throws
    // are also required to stay 15 cm apart.
    expect(Math.abs(com.offsetDM - football().com.offsetDM)).toBeGreaterThan(0.15);
  });

  it("keeps both web presets on the fixture numbers the Python reference audits", () => {
    for (const name of ["football", "frisbee"] as const) {
      const web = stateOf(SCRIPTED_PRESETS[name]);
      const shared = analyzeComTwistChecked(presetFixture[name].omega_rad_s, presetFixture[name].v_cm_m_s);
      expect(web.com.kind).toBe("screw");
      expect(Math.abs(web.com.offsetDM - shared.offsetDM)).toBeLessThan(PRESET_RECORD_ATOL);
      expect(Math.abs((web.com.leadMPerTurn as number) - (shared.leadMPerTurn as number)))
        .toBeLessThan(PRESET_RECORD_ATOL);
    }
  });
});

describe("correction 5: pitch in m/rad is not lead in m/turn", () => {
  it("keeps a factor of 2*pi between the two quantities", () => {
    const { com } = football();
    expect(FOOTBALL_LEAD_MPER_TURN).toBe(1.9817);
    expect(com.pitchMPerRad).toBeCloseTo(1.9817 / (2 * Math.PI), 12);
    expect(com.leadMPerTurn).toBeCloseTo(1.9817, 12);
    expect((com.leadMPerTurn as number) / (com.pitchMPerRad as number)).toBeCloseTo(2 * Math.PI, 12);
    const slow = analyzeComTwistChecked([0, 0, 2], [0, 0, 1]);
    expect(slow.pitchMPerRad).toBeCloseTo(0.5, 12);
    expect(slow.leadMPerTurn).toBeCloseTo(Math.PI, 12);
  });
});

describe("correction 6: three singular states with scale-aware thresholds", () => {
  it("separates screwing, translating and resting motion", () => {
    expect(analyzeComTwistChecked([0, 0, 1], [0.0443, 0, 0.3154]).kind).toBe("screw");
    expect(analyzeComTwistChecked([0, 0, 0], [1, 0, 0]).kind).toBe("pure-translation");
    expect(analyzeComTwistChecked([0, 0, 0], [0, 0, 0]).kind).toBe("at-rest");
  });

  it("moves the boundary with the scene scale for one identical twist", () => {
    const omega: Vec3 = [0, 0, 1e-4];
    const velocity: Vec3 = [1e3, 0, 0];
    const millimetre = { ...METRE, lengthScaleM: 1e-6 };
    expect(resolveScrewThresholds(omega, velocity, METRE).epsOmegaRadS).toBeCloseTo(1e-6, 18);
    expect(resolveScrewThresholds(omega, velocity, millimetre).epsOmegaRadS).toBeCloseTo(1, 12);
    expect(analyzeComTwistChecked(omega, velocity, METRE).kind).toBe("screw");
    expect(analyzeComTwistChecked(omega, velocity, millimetre).kind).toBe("pure-translation");
    expect(sceneLengthScaleM(football().com, 0.0443)).toBeCloseTo(1.9817 / (2 * Math.PI), 12);
    expect([...TRACER_RADIUS_FACTORS]).toEqual([0.5, 1, 1.5]);
  });
});

describe("correction 7: the AffineDrift caveat is linked, not copied", () => {
  it("points at the AffineDrift screw-axes chapter over https", () => {
    expect(AFFINEDRIFT_SCREW_CAVEATS_URL).toMatch(
      /^https:\/\/github\.com\/D-sorganization\/AffineDrift\/blob\/main\/.*screw_axes\.qmd$/,
    );
  });
});

describe.each([{ path: tracerPath }, { path: frozenScrewPath }])("$path.name geometry contract", ({ path }) => {
  const { com } = football();

  it("rejects a COM offset parallel to the spin axis", () => {
    const axial: Vec3 = [0, 0, com.offsetDM];
    expect(() => path({ ...com, offsetFromComM: axial }, 0.1)).toThrow(RangeError);
  });

  it("requires a valid radius and at least two samples", () => {
    expect(() => path(com, -1)).toThrow(RangeError);
    expect(() => path(com, 0.1, 1)).toThrow(RangeError);
  });

  it("preserves the initial radius even when the reciprocal offset overflows", () => {
    const tiny = analyzeComTwistChecked([0, 0, 1], [Number.MIN_VALUE, 0, 0]);
    expect(path(tiny, 1, 2)[0]).toEqual([0, 1, 0]);
  });

  it("refuses nonfinite positions for rotation and translation", () => {
    const wide = analyzeComTwistChecked([0, 0, 1], [1e308, 0, 0], { ...METRE, epsRel: 0 });
    const translation = analyzeComTwistChecked([0, 0, 0], [1, 0, 0]);
    expect(() => path(wide, 0, 2)).toThrow(RangeError);
    expect(() => path(translation, Number.MAX_VALUE)).toThrow(RangeError);
  });
});
