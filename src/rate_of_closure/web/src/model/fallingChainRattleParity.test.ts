import { describe, expect, it, vi } from "vitest";

import type { BalancePeaks } from "./fallingChainBalance";
import * as core from "./fallingChainRattleCore";
import fixture from "./__fixtures__/falling_chain_rattle_parity_v1.json";
import {
  rattleStep,
  runFreeFall,
  runSupportedUDrop,
  runTaperedWhip,
  totalEnergyJ,
  type ChainState,
  type ChainTopology,
} from "./fallingChainRattle";

const expectConserved = (result: BalancePeaks) => {
  expect(result.maxRelativeLinkDrift).toBeLessThanOrEqual(1e-10);
  expect(result.maxTangencyError).toBeLessThanOrEqual(1e-10);
  expect(result.linearMomentumResidual).toBeLessThan(1e-6);
  expect(result.angularMomentumResidual).toBeLessThan(1e-6);
  expect(result.energyResidual).toBeLessThan(1e-6);
};

const parameters = fixture.parameters;
const goldens = fixture.goldens;
const validWhip = {
  timestepS: parameters.whip.timestep_s,
  links: parameters.whip.links,
  lengthM: parameters.whip.length_m,
  totalMassKg: parameters.whip.total_mass_kg,
  taperRatio: parameters.whip.taper_ratio,
  launchWorkJ: parameters.whip.launch_work_j,
};

const relativeChange = (updated: number, baseline: number): number =>
  Math.abs(updated - baseline) / Math.abs(baseline);

describe("falling-chain RATTLE browser mirror parity", () => {
  it.each([
    { links: 1, lengthM: 2, totalMassKg: 3, masses: [1.5, 1.5] },
    { links: 3, lengthM: 1.5, totalMassKg: 6, masses: [1, 2, 2, 1] },
    {
      links: parameters.free_fall.links,
      lengthM: parameters.free_fall.length_m,
      totalMassKg: parameters.free_fall.total_mass_kg,
      masses: goldens.free_fall_node_masses_kg,
    },
  ])("passes half-link masses to RATTLE for $links free-fall links", ({ masses, ...mesh }) => {
    // Uniform acceleration and zero tension alone cannot detect a different mesh.
    const step = vi.spyOn(core, "rattleStep");
    const timestepS = parameters.free_fall.timestep_s;
    try {
      runFreeFall({
        ...mesh,
        timestepS,
        durationS: timestepS,
        gravityMS2: parameters.free_fall.gravity_m_s2,
      });
      expect(step).toHaveBeenCalledTimes(1);
      expect(step.mock.calls[0][0].nodeMassesKg).toEqual(masses);
    } finally {
      step.mockRestore();
    }
  });

  it("reproduces the Python free-fall benchmark for the shared record", () => {
    const result = runFreeFall({
      timestepS: parameters.free_fall.timestep_s,
      links: parameters.free_fall.links,
      lengthM: parameters.free_fall.length_m,
      totalMassKg: parameters.free_fall.total_mass_kg,
      gravityMS2: parameters.free_fall.gravity_m_s2,
    });

    expect(result.links).toBe(parameters.free_fall.links);
    expect(result.shapeDriftM).toBeLessThanOrEqual(1e-12 * result.lengthM);
    expect(result.maxTensionN).toBeLessThanOrEqual(
      1e-10 * result.totalMassKg * result.gravityMS2,
    );
    expect(result.nodeAccelerationSpreadMS2).toBeLessThanOrEqual(
      1e-10 * result.gravityMS2,
    );
    expectConserved(result);
    expect(result.maxTensionN).toBeCloseTo(goldens.free_fall_max_tension_n, 10);
    expect(result.shapeDriftM).toBeCloseTo(goldens.free_fall_shape_drift_m, 12);
  });

  it("reproduces the Python support impulse for the shared U-drop record", () => {
    const result = runSupportedUDrop({
      timestepS: parameters.supported_drop.timestep_s,
      chords: parameters.supported_drop.chords,
      legSegments: parameters.supported_drop.leg_segments,
      lengthM: parameters.supported_drop.length_m,
      totalMassKg: parameters.supported_drop.total_mass_kg,
      gravityMS2: parameters.supported_drop.gravity_m_s2,
    });

    expect(result.linkCount).toBe(goldens.supported_drop_links);
    result.supportImpulseNs.forEach((component, axis) => {
      expect(component).toBeCloseTo(goldens.support_impulse_ns[axis], 10);
    });
    expect(result.durationS).toBeCloseTo(goldens.supported_drop_duration_s, 12);
    expectConserved(result);
    // Peak over the entire Python trajectory, including the final partial step.
    expect(relativeChange(result.energyResidual, goldens.supported_drop_peak_energy_residual))
      .toBeLessThan(1e-6);
    expect(result.supportImpulseNormNs / goldens.support_impulse_norm_ns).toBeCloseTo(1, 9);
  });

  it("converges U-drop support impulse within 1% under timestep halving and mesh doubling", () => {
    const baseParams = {
      timestepS: parameters.supported_drop.timestep_s,
      chords: parameters.supported_drop.chords,
      legSegments: parameters.supported_drop.leg_segments,
      lengthM: parameters.supported_drop.length_m,
      totalMassKg: parameters.supported_drop.total_mass_kg,
      gravityMS2: parameters.supported_drop.gravity_m_s2,
    };
    const base = runSupportedUDrop(baseParams);
    const finerTime = runSupportedUDrop({
      ...baseParams,
      timestepS: baseParams.timestepS / 2,
    });
    const finerMesh = runSupportedUDrop({
      ...baseParams,
      chords: baseParams.chords * 2,
      legSegments: baseParams.legSegments * 2,
    });

    [base, finerTime, finerMesh].forEach(expectConserved);
    for (const refined of [finerTime, finerMesh]) {
      const delta = Math.hypot(
        refined.supportImpulseNs[0] - base.supportImpulseNs[0],
        refined.supportImpulseNs[1] - base.supportImpulseNs[1],
      );
      expect(delta / base.supportImpulseNormNs).toBeLessThanOrEqual(0.01);
    }
  });

  it("converges U-drop support impulse within 1% under independent leg or chord refinement", () => {
    const baseParams = {
      timestepS: parameters.supported_drop.timestep_s,
      chords: parameters.supported_drop.chords,
      legSegments: parameters.supported_drop.leg_segments,
      lengthM: parameters.supported_drop.length_m,
      totalMassKg: parameters.supported_drop.total_mass_kg,
      gravityMS2: parameters.supported_drop.gravity_m_s2,
    };
    const base = runSupportedUDrop(baseParams);
    const finerLegs = runSupportedUDrop({ ...baseParams, legSegments: baseParams.legSegments * 4 });
    const finerChords = runSupportedUDrop({ ...baseParams, chords: baseParams.chords * 2 });

    [base, finerLegs, finerChords].forEach(expectConserved);
    expect(relativeChange(finerLegs.supportImpulseNormNs, base.supportImpulseNormNs)).toBeLessThanOrEqual(0.01);
    expect(relativeChange(finerChords.supportImpulseNormNs, base.supportImpulseNormNs)).toBeLessThanOrEqual(0.01);
  });

  it("reproduces the Python whip amplification for the shared record", () => {
    const result = runTaperedWhip(validWhip);

    expectConserved(result);
    expect(relativeChange(result.energyResidual, goldens.whip_peak_energy_residual))
      .toBeLessThan(1e-8);
    expect(result.workRelativeMismatch).toBeLessThan(1e-6);
    expect(result.maxInitialTangencyError).toBeLessThan(1e-10);
    expect(result.windowS).toBeCloseTo(goldens.whip_window_s, 12);
    expect(goldens.amplification_exceeds_unity).toBe(true);
    expect(result.amplificationRatio).toBeGreaterThan(1.0);
    expect(result.amplificationRatio / goldens.whip_amplification_ratio).toBeCloseTo(1, 6);
    expect(result.uniformPeakTipSpeedMs / goldens.uniform_peak_tip_speed_m_s).toBeCloseTo(1, 6);
    expect(result.taperedPeakTipSpeedMs / goldens.tapered_peak_tip_speed_m_s).toBeCloseTo(1, 6);
  });

  it.each([20, parameters.whip.links])(
    "converges within 1% under timestep halving and mesh doubling from %i links",
    (links) => {
      const inputs = { ...validWhip, links };
      const base = runTaperedWhip(inputs);
      const finerTime = runTaperedWhip({ ...inputs, timestepS: inputs.timestepS / 2 });
      const finerMesh = runTaperedWhip({ ...inputs, links: links * 2 });
      for (const result of [base, finerTime, finerMesh]) {
        expectConserved(result);
        expect(result.workRelativeMismatch).toBeLessThan(1e-6);
        expect(result.amplificationRatio).toBeGreaterThan(1);
        expect(relativeChange(result.amplificationRatio, base.amplificationRatio))
          .toBeLessThanOrEqual(0.01);
      }
    },
  );

  it("also amplifies at 32 links", () => {
    const result = runTaperedWhip({ ...validWhip, links: 32 });
    expectConserved(result);
    expect(result.workRelativeMismatch).toBeLessThan(1e-6);
    expect(result.amplificationRatio).toBeGreaterThan(1);
  });

  it("records the same launch work as the canonical Python core", () => {
    const result = runTaperedWhip(validWhip);

    expect(result.uniformLaunchWorkJ / goldens.uniform_launch_work_j).toBeCloseTo(1, 12);
    expect(result.taperedLaunchWorkJ / goldens.tapered_launch_work_j).toBeCloseTo(1, 12);
  });
});

describe("falling-chain RATTLE browser mirror boundary validation", () => {
  const validDrop = {
    timestepS: parameters.supported_drop.timestep_s,
    chords: parameters.supported_drop.chords,
    legSegments: parameters.supported_drop.leg_segments,
    lengthM: parameters.supported_drop.length_m,
    totalMassKg: parameters.supported_drop.total_mass_kg,
    gravityMS2: parameters.supported_drop.gravity_m_s2,
  };
  const validFreeFall = {
    timestepS: parameters.free_fall.timestep_s,
    links: parameters.free_fall.links,
    lengthM: parameters.free_fall.length_m,
    totalMassKg: parameters.free_fall.total_mass_kg,
    gravityMS2: parameters.free_fall.gravity_m_s2,
  };
  const validTopology: ChainTopology = {
    linkLengthsM: [0.5, 0.5],
    nodeMassesKg: [0.25, 0.5, 0.25],
    fixedNodeIndices: [0],
  };
  const validState: ChainState = {
    positionsM: [
      [0, 0],
      [0.5, 0],
      [1.0, 0],
    ],
    velocitiesMs: [
      [0, 0],
      [0, 0],
      [0, 0],
    ],
  };

  it.each([
    // Unit tip mass, dt = 1/128. Scale heights, gravity and force by d.
    // With g/d = 2^-28 the normalized free drift h = 2^-43
    // passes SHAKE, so d times the velocity multiplier gives -(g/d) / (sign - h).
    [0.5, -1, 2 ** -28, 32768 / (2 ** 43 + 1)],
    [2, 1, 2 ** -28, -32768 / (2 ** 43 - 1)],
    // With g/d = 2^-7 one Newton correction is needed. Both kicks contribute.
    // For p = sign - h and q = (p + 1/p)/2, the exact combined tension
    // ((p-q)/sign + (q-sign-h)/q) / dt² rounds to the values below.
    [1, -1, 2 ** -7, 2 ** -7 - 2 ** -53],
    [1, 1, 2 ** -7, -(2 ** -7 - 2 ** -53)],
  ])("uses prescribed length for signed tension at d=%s, sign=%s, g/d=%s", (length, sign, gravity, expected) => {
    const step = rattleStep(
      { linkLengthsM: [length], nodeMassesKg: [1, 1], fixedNodeIndices: [0] },
      { positionsM: [[0, 0], [0, sign * length]], velocitiesMs: [[0, 0], [0, 0]] },
      1 / 128,
      gravity * length,
    );
    expect(step.linkTensionsN).toEqual([expected * length]);
  });

  it("bounds the full squared-length defect after a transverse kick", () => {
    // A unit link with a pinned base has predicted defect (5/4 * 2^-20)^2.
    // The full defect exceeds 1e-12 even though the constraint C does not.
    const dt = 2 ** -20;
    const speed = 5 / 4;
    const predictedDefect = (speed * dt) ** 2;
    expect(predictedDefect).toBeGreaterThan(1e-12);
    expect(predictedDefect / 2).toBeLessThan(1e-12);
    const step = rattleStep(
      { linkLengthsM: [1], nodeMassesKg: [1, 1], fixedNodeIndices: [0] },
      { positionsM: [[0, 0], [1, 0]], velocitiesMs: [[0, 0], [0, speed]] },
      dt,
      0,
    );
    const [x, y] = step.state.positionsM[1];
    expect(y).toBe(speed * dt);
    expect(Math.abs(x * x + y * y - 1)).toBeLessThanOrEqual(1e-12);
  });

  it("stops gravity benchmarks at the requested horizon", () => {
    const durationS = validFreeFall.timestepS / 4;
    expect(runFreeFall({ ...validFreeFall, durationS }).durationS).toBe(durationS);
    const drop = runSupportedUDrop(validDrop);
    expect(drop.durationS).toBe(0.5 * Math.sqrt(validDrop.lengthM / validDrop.gravityMS2));
  });

  it("excludes whip peaks beyond the window using a partial last step", () => {
    // Python reference restarted after 42 full steps for the final 2/256 s.
    const whip = runTaperedWhip({ ...validWhip, links: 2, timestepS: 3 / 256, launchWorkJ: 0.5 });
    expect(whip.windowS).toBe(0.5);
    expect(whip.uniformPeakTipSpeedMs).toBeCloseTo(0.6221518018007826, 10);
    expect(whip.taperedPeakTipSpeedMs).toBeCloseTo(0.6846466461003633, 10);
  });

  it("counts a partial final step against the canonical solver budget", () => {
    const timestepS = 1 / 65536;
    const durationS = 50000.25 * timestepS;
    expect(() => runFreeFall({ ...validFreeFall, links: 1, timestepS, durationS })).toThrow(/budget/);
  });

  it("rejects invalid runSupportedUDrop parameters at the boundary", () => {
    expect(() => runSupportedUDrop({ ...validDrop, totalMassKg: -1 })).toThrow(/totalMassKg/);
    expect(() => runSupportedUDrop({ ...validDrop, chords: 8.5 })).toThrow(/chords/);
    expect(() => runSupportedUDrop({ ...validDrop, chords: 7 })).toThrow(/chords/);
    expect(() => runSupportedUDrop({ ...validDrop, legSegments: 0 })).toThrow(/legSegments/);
    expect(() => runSupportedUDrop({ ...validDrop, legSegments: 2.5 })).toThrow(/legSegments/);
    expect(() => runSupportedUDrop({ ...validDrop, lengthM: 0 })).toThrow(/lengthM/);
    expect(() => runSupportedUDrop({ ...validDrop, gravityMS2: -9.8 })).toThrow(/gravityMS2/);
    expect(() => runSupportedUDrop({ ...validDrop, timestepS: Number.NaN })).toThrow(/timestepS/);
    expect(() =>
      runSupportedUDrop({ ...validDrop, timestepS: true as unknown as number }),
    ).toThrow(/timestepS/);
  });

  it("rejects invalid runTaperedWhip and runFreeFall parameters at the boundary", () => {
    expect(() => runTaperedWhip({ ...validWhip, links: 1 })).toThrow(/links/);
    expect(() => runTaperedWhip({ ...validWhip, links: 20.5 })).toThrow(/links/);
    expect(() => runTaperedWhip({ ...validWhip, taperRatio: 0.5 })).toThrow(/taperRatio/);
    expect(() => runTaperedWhip({ ...validWhip, taperRatio: Number.POSITIVE_INFINITY })).toThrow(/taperRatio/);
    expect(() => runTaperedWhip({ ...validWhip, launchWorkJ: 0 })).toThrow(/launchWorkJ/);
    expect(() =>
      runTaperedWhip({ ...validWhip, launchWorkJ: true as unknown as number }),
    ).toThrow(/launchWorkJ/);

    expect(() => runFreeFall({ ...validFreeFall, links: 0 })).toThrow(/links/);
    expect(() => runFreeFall({ ...validFreeFall, links: 4.5 })).toThrow(/links/);
    expect(() => runFreeFall({ ...validFreeFall, totalMassKg: -1 })).toThrow(/totalMassKg/);
    expect(() => runFreeFall({ ...validFreeFall, durationS: 0 })).toThrow(/durationS/);
    expect(() =>
      runFreeFall({ ...validFreeFall, timestepS: Number.POSITIVE_INFINITY }),
    ).toThrow(/timestepS/);
  });

  it("rejects invalid topology, state, timestep, and gravity in rattleStep and totalEnergyJ", () => {
    expect(() => rattleStep(validTopology, validState, 0, 9.8)).toThrow(/dtS/);
    expect(() => rattleStep(validTopology, validState, Number.NaN, 9.8)).toThrow(/dtS/);
    expect(() => rattleStep(validTopology, validState, true as unknown as number, 9.8)).toThrow(/dtS/);
    expect(() => rattleStep(validTopology, validState, 1e-4, -1)).toThrow(/gravityMS2/);
    expect(() => rattleStep(validTopology, validState, 1e-4, Number.POSITIVE_INFINITY)).toThrow(/gravityMS2/);
    expect(() => totalEnergyJ(validTopology, validState, Number.NaN)).toThrow(/gravityMS2/);

    expect(() =>
      rattleStep({ ...validTopology, linkLengthsM: [] }, validState, 1e-4, 9.8),
    ).toThrow(/linkLengthsM/);
    expect(() =>
      rattleStep({ ...validTopology, linkLengthsM: [0.5, -0.5] }, validState, 1e-4, 9.8),
    ).toThrow(/linkLengthsM/);
    expect(() =>
      rattleStep({ ...validTopology, nodeMassesKg: [0.5, 0.5] }, validState, 1e-4, 9.8),
    ).toThrow(/nodeMassesKg/);
    expect(() =>
      rattleStep({ ...validTopology, nodeMassesKg: [0.5, 0, 0.5] }, validState, 1e-4, 9.8),
    ).toThrow(/nodeMassesKg/);
    expect(() =>
      rattleStep({ ...validTopology, fixedNodeIndices: [0, 0] }, validState, 1e-4, 9.8),
    ).toThrow(/fixedNodeIndices/);
    expect(() =>
      rattleStep({ ...validTopology, fixedNodeIndices: [0, 1] }, validState, 1e-4, 9.8),
    ).toThrow(/fixedNodeIndices/);
    expect(() =>
      rattleStep({ ...validTopology, fixedNodeIndices: [3] }, validState, 1e-4, 9.8),
    ).toThrow(/fixedNodeIndices/);
    expect(() =>
      rattleStep({ ...validTopology, fixedNodeIndices: [0.5] }, validState, 1e-4, 9.8),
    ).toThrow(/fixedNodeIndices/);

    expect(() =>
      rattleStep(
        validTopology,
        { ...validState, positionsM: [[0, 0], [0.5, 0]] },
        1e-4,
        9.8,
      ),
    ).toThrow(/positionsM/);
    expect(() =>
      rattleStep(
        validTopology,
        {
          ...validState,
          positionsM: [[0, 0], [Number.NaN, 0], [1, 0]],
        },
        1e-4,
        9.8,
      ),
    ).toThrow(/positionsM/);
    expect(() =>
      rattleStep(
        validTopology,
        {
          ...validState,
          velocitiesMs: [[0, 0], [0, Number.POSITIVE_INFINITY], [0, 0]],
        },
        1e-4,
        9.8,
      ),
    ).toThrow(/velocitiesMs/);
  });
});
