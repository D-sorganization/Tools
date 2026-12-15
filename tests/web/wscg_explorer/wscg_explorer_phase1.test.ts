import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import {
  WscgContractError, assertNoForbiddenPurchaseLinks, canonicalJson, computeHandMidpointTrace,
  computeNetWrench, getReferenceFrameArrays, validateWscgFixtureAndManifest,
  type WscgExplorerFixture, type WscgManifest,
} from "../../../src/web/wscg_explorer/contracts";
import { renderWscgExplorerMarkup } from "../../../src/web/wscg_explorer/WscgExplorerView";
const FORBIDDEN_PURCHASE_TOKENS = ["vimeo.com/ondemand", "golfscience.org/wsgc-2024", "purchase_url", "paid-card"] as const;
function sha256Hex(text: string): string { return createHash("sha256").update(text, "utf8").digest("hex"); }

describe("Tools#6389 WSCG ZTCF/ZVCF Explorer Phase 1 (DbC & CI Pins)", () => {
  const fixturePath = resolve("tests/fixtures/wscg_explorer/a1_141_reference.v1.json");
  const raw = JSON.parse(readFileSync(fixturePath, "utf8")) as { manifest: WscgManifest; fixture: WscgExplorerFixture };

  it("enforces A1 141-frame count, SHA-256 pin, and CI physical/numerical bounds", () => {
    expect(raw.manifest.frame_count).toBe(141);
    expect(raw.fixture.time_s).toHaveLength(141);
    expect(sha256Hex(canonicalJson(raw.fixture))).toBe(raw.manifest.payload_sha256);
    const validated = validateWscgFixtureAndManifest(raw.fixture, raw.manifest);
    expect(validated.ci_pins.det_r_max_err).toBeLessThanOrEqual(1e-12);
    expect(validated.ci_pins.targetward_dot).toBeGreaterThan(0);
    expect(validated.ci_pins.delta_max).toBeLessThanOrEqual(1.3e-13);
    expect(validated.ci_pins.rms_velocity_m_s).toBeCloseTo(0.39, 2);
  });
  it("guarantees bit-identical Float64Array buffers across repeated extractions", () => {
    const first = getReferenceFrameArrays(raw.fixture);
    const second = getReferenceFrameArrays(raw.fixture);
    expect(new Uint8Array(first.ztcf.buffer)).toEqual(new Uint8Array(second.ztcf.buffer));
    expect(new Uint8Array(first.zvcf.buffer)).toEqual(new Uint8Array(second.zvcf.buffer));
  });
  it("fails closed on SHA-256 mismatch, det(R)=-1 reflection, or DELTA > 1.3e-13", () => {
    const badShaManifest = { ...raw.manifest, payload_sha256: "0".repeat(64) };
    expect(() => validateWscgFixtureAndManifest(raw.fixture, badShaManifest)).toThrow(WscgContractError);
    const reflected = structuredClone(raw.fixture);
    reflected.frames[0].rotation_matrix[0][0] *= -1; // det(R) = -1
    expect(() => validateWscgFixtureAndManifest(reflected, { ...raw.manifest, payload_sha256: sha256Hex(canonicalJson(reflected)) })).toThrow(WscgContractError);
    const driftedDelta = structuredClone(raw.fixture);
    driftedDelta.ci_metrics.delta_max = 1.4e-13;
    expect(() => validateWscgFixtureAndManifest(driftedDelta, { ...raw.manifest, payload_sha256: sha256Hex(canonicalJson(driftedDelta)) })).toThrow(WscgContractError);
  });
  it("renders description-first walkthrough + approved caption and omits purchase card/links", () => {
    const readmeText = readFileSync(resolve("src/web/wscg_explorer/README.md"), "utf8");
    const html = renderWscgExplorerMarkup(raw.fixture, raw.manifest);
    const combined = `${JSON.stringify(raw)}\n${html}\n${readmeText}`.toLowerCase();
    for (const token of FORBIDDEN_PURCHASE_TOKENS) expect(combined).not.toContain(token);
    expect(() => assertNoForbiddenPurchaseLinks(combined)).not.toThrow();
    const walkthroughIdx = html.indexOf('data-section="description-walkthrough"');
    const timelineIdx = html.indexOf('data-section="frame-scrubber"');
    expect(walkthroughIdx).toBeGreaterThan(-1);
    expect(timelineIdx).toBeGreaterThan(walkthroughIdx);
    expect(html).toContain(raw.fixture.approved_caption);
  });
  it("computes hand-midpoint trace and net wrench deterministically", () => {
    const trace = computeHandMidpointTrace(raw.fixture);
    const wrench = computeNetWrench(raw.fixture);
    const frame = raw.fixture.frames[0];
    expect([trace.length, wrench.length]).toEqual([141 * 3, 141 * 3]);
    for (let axis = 0; axis < 3; axis += 1) {
      expect(trace[axis]).toBeCloseTo((frame.left_hand[axis] + frame.right_hand[axis]) / 2, 12);
      expect(wrench[axis]).toBeCloseTo(frame.ztcf[axis] + frame.zvcf[axis], 12);
    }
    expect(new Uint8Array(trace.buffer)).toEqual(new Uint8Array(computeHandMidpointTrace(raw.fixture).buffer));
  });
  it("labels ZVCF pointwise DRIFT+CONTROL, fixed-scale quivers, sticky controls, provenance footer", () => {
    const html = renderWscgExplorerMarkup(raw.fixture, raw.manifest);
    const lower = html.toLowerCase();
    for (const text of ["pointwise drift + control", "no integrated trajectory", "fixed-scale"]) expect(lower).toContain(text);
    expect(html).toContain('data-section="provenance-footer"');
    expect(html).toContain(raw.manifest.payload_sha256);
    expect(html).toMatch(/position:\s*sticky/);
    expect(html.indexOf('data-section="frame-scrubber"')).toBeLessThan(html.indexOf('data-section="provenance-footer"'));
  });
});
