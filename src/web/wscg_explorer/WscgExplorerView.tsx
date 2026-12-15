import {
  WSCG_FRAME_COUNT, assertNoForbiddenPurchaseLinks, computeHandMidpointTrace, computeNetWrench,
  validateWscgFixtureAndManifest, type WscgExplorerFixture, type WscgManifest, type WscgWalkthroughStep,
} from "./contracts";
const HTML_ESCAPES: Record<string, string> = { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" };
const STYLES = [
  ".wscg-explorer{font-family:system-ui,sans-serif;max-width:960px;margin:0 auto;padding:1rem}",
  ".wscg-controls{position: sticky;top:0;z-index:2;background:#ffffff;border-bottom:1px solid #ccd4dd;padding:0.75rem 0}",
  ".wscg-provenance{font-size:0.8rem;color:#445566;border-top:1px solid #ccd4dd;margin-top:1rem}",
].join("\n");
function escapeHtml(value: string): string { return value.replace(/[&<>"']/g, (character) => HTML_ESCAPES[character]); }
function formatVec(values: Float64Array | number[]): string { return [0, 1, 2].map((axis) => values[axis].toFixed(6)).join(", "); }
function renderWalkthrough(steps: WscgWalkthroughStep[]): string {
  const items = steps.map((step) => `<li data-step="${step.step}"><strong>${escapeHtml(step.title)}</strong><p>${escapeHtml(step.description)}</p></li>`).join("");
  return `<section data-section="description-walkthrough" class="wscg-walkthrough"><h2>Description-first walkthrough</h2><ol>${items}</ol></section>`;
}
export function renderWscgExplorerMarkup(fixture: WscgExplorerFixture, manifest: WscgManifest): string {
  validateWscgFixtureAndManifest(fixture, manifest);
  const trace = computeHandMidpointTrace(fixture);
  const netWrench = computeNetWrench(fixture);
  const frameCount = fixture.frame_count;
  const html = [
    `<article class="wscg-explorer" data-dataset="${escapeHtml(fixture.dataset)}" data-frame-count="${frameCount}"><style>${STYLES}</style>`,
    `<header><h1>WSCG ZTCF/ZVCF Explorer</h1><p data-dataset-label>A1 reference (default)</p><figure><figcaption data-caption>${escapeHtml(fixture.approved_caption)}</figcaption></figure></header>`,
    renderWalkthrough(fixture.walkthrough),
    `<section data-section="frame-scrubber" class="wscg-controls"><h2>Frame controls</h2>`,
    `<label>Frame <input type="range" min="0" max="${frameCount - 1}" value="0" step="1" data-frame-range /></label>`,
    `<span data-frame-index>0</span> / ${WSCG_FRAME_COUNT - 1}`,
    `<p data-zvcf-label>${escapeHtml(fixture.zvcf_label)}</p>`,
    `<p data-quiver-note>${escapeHtml(`Fixed-scale MATLAB quivers (shared scale ${fixture.quiver_scale})`)}</p></section>`,
    `<section data-section="hand-midpoint-trace"><h2>${escapeHtml(fixture.hand_midpoint_label)}</h2>`,
    `<p data-trace-samples>${trace.length / 3} samples</p><p data-first-midpoint>${formatVec(trace)}</p></section>`,
    `<section data-section="net-wrench"><h2>${escapeHtml(fixture.net_wrench_label)}</h2>`,
    `<p data-first-base>BASE: ${formatVec(fixture.frames[0].base)}</p><p data-first-net-wrench>NET: ${formatVec(netWrench)}</p></section>`,
    `<footer data-section="provenance-footer" class="wscg-provenance"><p>${escapeHtml(manifest.provenance)}</p><p>Dataset ${escapeHtml(manifest.dataset)} - ${manifest.frame_count} frames - SHA-256 <code>${manifest.payload_sha256}</code></p></footer>`,
    `</article>`,
  ].join("\n");
  assertNoForbiddenPurchaseLinks(html);
  return html;
}
