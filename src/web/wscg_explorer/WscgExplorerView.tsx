import {
  WSCG_FRAME_COUNT,
  WscgContractError,
  assertNoForbiddenPurchaseLinks,
  computeHandMidpointTrace,
  computeNetWrench,
  validateWscgFixtureAndManifest,
  type WscgExplorerFixture,
  type WscgManifest,
  type WscgWalkthroughStep,
} from "./contracts";
import {
  A2_CAMERA_PRESETS,
  A2_MANDATORY_CAPTION,
  DEFAULT_A2_CONSTRUCTION_RULE,
  assertA2DefaultAllowed,
  assertNoForbiddenAssetTokens,
  evaluateA2GolferOverlay,
  formatA2MethodsFootnote,
  renderA2SchematicSvg,
  type A2CameraPreset,
  type A2GolferConstructionRule,
  type A2GripReachReport,
  type A2OverlayEvaluation,
  type A2VisualSignoffRecord,
} from "./a2_golfer";
import type { WscgCanonicalModel } from "./a2_canonical_model";

export interface WscgExplorerRenderOptions {
  viewMode?: "A1" | "A2";
  showIllustrativeGolfer?: boolean;
  frameIndex?: number;
  cameraPreset?: A2CameraPreset;
  a2Rule?: A2GolferConstructionRule;
  a2Signoff?: A2VisualSignoffRecord;
  requestA2AsDefault?: boolean;
  a2Model?: WscgCanonicalModel;
}

const HTML_ESCAPES: Record<string, string> = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
const STYLES = [
  ".wscg-explorer{font-family:system-ui,sans-serif;max-width:960px;margin:0 auto;padding:1rem}",
  ".wscg-controls{position: sticky;top:0;z-index:2;background:#ffffff;border-bottom:1px solid #ccd4dd;padding:0.75rem 0}",
  ".wscg-a2-panel{border:1px solid #d5dde5;border-radius:6px;padding:0.75rem;margin:1rem 0;background:#f8fafc}",
  ".wscg-explorer svg{max-width:100%;height:auto}",
  ".wscg-explorer code{overflow-wrap:anywhere}",
  ".wscg-a2-footnote{overflow-wrap:anywhere;font-size:0.78rem;color:#475569;margin-top:0.5rem}",
  ".wscg-provenance{font-size:0.8rem;color:#445566;border-top:1px solid #ccd4dd;margin-top:1rem}",
].join("\n");

function escapeHtml(value: string): string {
  return value.replace(/[&<>"']/g, (character) => HTML_ESCAPES[character]);
}

function formatVec(values: Float64Array | number[]): string {
  return [0, 1, 2].map((axis) => values[axis].toFixed(6)).join(", ");
}

function renderWalkthrough(steps: WscgWalkthroughStep[]): string {
  const items = steps
    .map((step) => `<li data-step="${step.step}"><strong>${escapeHtml(step.title)}</strong><p>${escapeHtml(step.description)}</p></li>`)
    .join("");
  return `<section data-section="description-walkthrough" class="wscg-walkthrough"><h2>Description-first walkthrough</h2><ol>${items}</ol></section>`;
}

function renderCameraPresetButtons(activePreset: A2CameraPreset): string {
  return A2_CAMERA_PRESETS.map((preset) => {
    const selected = preset === activePreset ? "true" : "false";
    return `<button type="button" data-camera-preset-btn="${preset}" aria-pressed="${selected}">${escapeHtml(preset)}</button>`;
  }).join(" ");
}

const percent = (ratio: number): string => `${(ratio * 100).toFixed(1)}%`;

function renderGripReachLine(report: A2GripReachReport | null): string {
  if (!report) return "";
  const status = report.ok ? "ok" : "failed";
  return `<p data-a2-grip-reach="${status}">Both hands on grip: ${report.grip_ok_count}/${report.frames_checked} (max slip ${report.max_grip_separation_err_m.toExponential(2)} m) | Arms within reach: ${report.reach_ok_count}/${report.frames_checked} | Reach (lead/trail): ${percent(report.max_reach_ratio.left)} / ${percent(report.max_reach_ratio.right)} of arm length | Archive hand gaps (comparison only): ${report.archive_grip_max_gap_m.left.toFixed(3)} / ${report.archive_grip_max_gap_m.right.toFixed(3)} m</p>`;
}

function renderA2Section(
  evaluation: A2OverlayEvaluation,
  frameIndex: number,
  cameraPreset: A2CameraPreset,
): string {
  const signoffStatus = evaluation.signoff_manifest.signoff.status;
  if (!evaluation.available || !evaluation.poses) {
    const reason = evaluation.report.blocked_reason ?? "A2 model golfer blocked.";
    return [
      `<section data-section="a2-illustrative-golfer" data-a2-status="blocked" data-a2-signoff-status="${escapeHtml(signoffStatus)}" class="wscg-a2-panel">`,
      `<h2>A2 Model Golfer (Blocked)</h2>`,
      `<p data-a2-blocked-reason>${escapeHtml(reason)}</p>`,
      `</section>`,
    ].join("\n");
  }
  const pose = evaluation.poses[frameIndex];
  const rep = evaluation.report;
  const footnote = formatA2MethodsFootnote(evaluation.rule, evaluation.rule_sha256, evaluation.report);
  return [
    `<section data-section="a2-illustrative-golfer" data-a2-status="active" data-a2-signoff-status="${escapeHtml(signoffStatus)}" class="wscg-a2-panel">`,
    `<h2>A2 Model Golfer (Toggleable Overlay)</h2>`,
    `<figure>${renderA2SchematicSvg(pose, cameraPreset)}<figcaption data-a2-caption>${escapeHtml(A2_MANDATORY_CAPTION)}</figcaption></figure>`,
    `<p data-a2-checks>Model frame ${pose.frame_index} at model t = ${pose.time_s.toFixed(4)} s (${escapeHtml(pose.mode)}) | Loop closure held: ${rep.closure_ok_count}/${rep.frames_checked} (max ${rep.max_closure_error_m.toExponential(2)} m) | Archive hand-midpoint gap (comparison only): ${pose.archive_hand_midpoint_gap_m.toFixed(3)} m</p>`,
    renderGripReachLine(evaluation.grip_reach),
    `<p data-a2-signoff-note>Visual sign-off: ${escapeHtml(signoffStatus)}${evaluation.signoff_manifest.default_view_allowed ? " (default promotion permitted; A1 remains one click away)" : " (A1 remains default)"}</p>`,
    `<aside data-section="a2-methods-footnote" class="wscg-a2-footnote">${escapeHtml(footnote)}</aside>`,
    `</section>`,
  ].join("\n");
}

export function renderWscgExplorerMarkup(
  fixture: WscgExplorerFixture,
  manifest: WscgManifest,
  options: WscgExplorerRenderOptions = {},
): string {
  validateWscgFixtureAndManifest(fixture, manifest);
  const frameCount = fixture.frame_count;
  const frameIndex = options.frameIndex ?? 0;
  if (!Number.isInteger(frameIndex) || frameIndex < 0 || frameIndex >= frameCount) {
    throw new WscgContractError(`frameIndex out of range: ${frameIndex}`);
  }
  const cameraPreset: A2CameraPreset = options.cameraPreset ?? "face-on";
  if (!(A2_CAMERA_PRESETS as readonly string[]).includes(cameraPreset)) {
    throw new WscgContractError(`unsupported cameraPreset: ${cameraPreset}`);
  }
  const wantsA2 = Boolean(options.showIllustrativeGolfer || options.viewMode === "A2" || options.requestA2AsDefault);
  const evaluation = wantsA2
    ? evaluateA2GolferOverlay(fixture, manifest, options.a2Rule ?? DEFAULT_A2_CONSTRUCTION_RULE, options.a2Signoff, options.a2Model)
    : null;
  if (options.requestA2AsDefault && evaluation) {
    assertA2DefaultAllowed(evaluation);
  }
  const activeView: "A1" | "A2" = evaluation && evaluation.available ? "A2" : "A1";
  const trace = computeHandMidpointTrace(fixture);
  const netWrench = computeNetWrench(fixture);
  const a2Markup = evaluation ? renderA2Section(evaluation, frameIndex, cameraPreset) : "";
  const html = [
    `<article class="wscg-explorer" data-dataset="${escapeHtml(fixture.dataset)}" data-active-view="${activeView}" data-frame-count="${frameCount}"><style>${STYLES}</style>`,
    `<header><h1>WSCG ZTCF/ZVCF Explorer</h1><p data-dataset-label>${activeView === "A2" ? "A2 canonical-model golfer overlay (A1 reference one click away)" : "A1 reference (default)"}</p><figure><figcaption data-caption>${escapeHtml(fixture.approved_caption)}</figcaption></figure></header>`,
    renderWalkthrough(fixture.walkthrough),
    `<section data-section="frame-scrubber" class="wscg-controls"><h2>Frame controls</h2>`,
    `<label>Frame <input type="range" min="0" max="${frameCount - 1}" value="${frameIndex}" step="1" data-frame-range /></label>`,
    `<span data-frame-index>${frameIndex}</span> / ${WSCG_FRAME_COUNT - 1}`,
    `<div data-view-controls><button type="button" data-view-a1 aria-pressed="${activeView === "A1" ? "true" : "false"}">A1 Reference</button> <button type="button" data-a2-toggle aria-pressed="${activeView === "A2" ? "true" : "false"}">A2 Model Golfer</button> ${renderCameraPresetButtons(cameraPreset)}</div>`,
    `<p data-zvcf-label>${escapeHtml(fixture.zvcf_label)}</p>`,
    `<p data-quiver-note>${escapeHtml(`Fixed-scale MATLAB quivers (shared scale ${fixture.quiver_scale})`)}</p></section>`,
    a2Markup,
    `<section data-section="hand-midpoint-trace"><h2>${escapeHtml(fixture.hand_midpoint_label)}</h2>`,
    `<p data-trace-samples>${trace.length / 3} samples</p><p data-first-midpoint>${formatVec(trace)}</p></section>`,
    `<section data-section="net-wrench"><h2>${escapeHtml(fixture.net_wrench_label)}</h2>`,
    `<p data-first-base>BASE: ${formatVec(fixture.frames[0].base)}</p><p data-first-net-wrench>NET: ${formatVec(netWrench)}</p></section>`,
    `<footer data-section="provenance-footer" class="wscg-provenance"><p>${escapeHtml(manifest.provenance)}</p><p>Dataset ${escapeHtml(manifest.dataset)} - ${manifest.frame_count} frames - SHA-256 <code>${manifest.payload_sha256}</code></p></footer>`,
    `</article>`,
  ].filter(Boolean).join("\n");
  assertNoForbiddenPurchaseLinks(html);
  assertNoForbiddenAssetTokens(html);
  return html;
}
