import { describe, expect, it } from "vitest";

import fixture from "./__fixtures__/falling_chain_rattle_parity_v1.json";
import { runSupportedUDrop, runTaperedWhip } from "./fallingChainRattle";

const parameters = fixture.parameters;
const goldens = fixture.goldens;

describe("falling-chain RATTLE browser mirror parity", () => {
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
    expect(result.durationS).toBeCloseTo(goldens.supported_drop_duration_s, 12);
    expect(result.energyResidual).toBeLessThan(1e-6);
    expect(result.supportImpulseNormNs / goldens.support_impulse_norm_ns).toBeCloseTo(1, 9);
  });

  it("reproduces the Python whip amplification for the shared record", () => {
    const result = runTaperedWhip({
      timestepS: parameters.whip.timestep_s,
      links: parameters.whip.links,
      lengthM: parameters.whip.length_m,
      totalMassKg: parameters.whip.total_mass_kg,
      taperRatio: parameters.whip.taper_ratio,
      launchWorkJ: parameters.whip.launch_work_j,
    });

    expect(result.workRelativeMismatch).toBeLessThan(1e-6);
    expect(result.maxInitialTangencyError).toBeLessThan(1e-10);
    expect(result.windowS).toBeCloseTo(goldens.whip_window_s, 12);
    expect(goldens.amplification_exceeds_unity).toBe(true);
    expect(result.amplificationRatio / goldens.whip_amplification_ratio).toBeCloseTo(1, 6);
    expect(result.uniformPeakTipSpeedMs / goldens.uniform_peak_tip_speed_m_s).toBeCloseTo(1, 6);
    expect(result.taperedPeakTipSpeedMs / goldens.tapered_peak_tip_speed_m_s).toBeCloseTo(1, 6);
  });

  it("records the same launch work as the canonical Python core", () => {
    const result = runTaperedWhip({
      timestepS: parameters.whip.timestep_s,
      links: parameters.whip.links,
      lengthM: parameters.whip.length_m,
      totalMassKg: parameters.whip.total_mass_kg,
      taperRatio: parameters.whip.taper_ratio,
      launchWorkJ: parameters.whip.launch_work_j,
    });

    expect(result.uniformLaunchWorkJ / goldens.uniform_launch_work_j).toBeCloseTo(1, 12);
    expect(result.taperedLaunchWorkJ / goldens.tapered_launch_work_j).toBeCloseTo(1, 12);
  });
});
