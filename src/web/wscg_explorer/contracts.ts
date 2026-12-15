import { createHash } from "node:crypto";
export const WSCG_FRAME_COUNT = 141;
export const WSCG_PINS = { orthogonality_max_err: 1e-12, det_r_max_err: 1e-12, targetward_unit_err: 1e-12, delta_max: 1.3e-13, rms_velocity_m_s: 0.39, rms_velocity_tol: 0.005 } as const;
export class WscgContractError extends Error { constructor(message: string) { super(message); this.name = "WscgContractError"; } }
export type Vec3 = [number, number, number];
export type Mat3 = [Vec3, Vec3, Vec3];
export interface WscgFrame { rotation_matrix: Mat3; base: Vec3; ztcf: Vec3; zvcf: Vec3; left_hand: Vec3; right_hand: Vec3; }
export interface WscgCiMetrics { det_r_max_err: number; orthogonality_max_err: number; targetward_dot: number; delta_max: number; rms_velocity_m_s: number; }
export interface WscgWalkthroughStep { step: number; title: string; description: string; }
export interface WscgExplorerFixture {
  schema: string; dataset: string; frame_count: number; time_s: number[]; velocity_m_s: number[];
  target_frame_index: number; targetward_e_hat: Vec3; frames: WscgFrame[]; ci_metrics: WscgCiMetrics;
  zvcf_mode: string; zvcf_label: string; quiver_fixed_scale: boolean; quiver_scale: number; hand_midpoint_label: string; net_wrench_label: string;
  walkthrough: WscgWalkthroughStep[]; approved_caption: string;
}
export interface WscgManifest { schema: string; dataset: string; frame_count: number; payload_sha256: string; provenance: string; }
export type WscgCiPins = WscgCiMetrics;
export interface ValidatedWscgFixture { fixture: WscgExplorerFixture; manifest: WscgManifest; ci_pins: WscgCiPins; }
export interface ReferenceFrameArrays { ztcf: Float64Array; zvcf: Float64Array; }
const FORBIDDEN_LINK_TOKENS = ["vimeo" + ".com/ondemand", "golfscience" + ".org/wsgc-2024", "purchase" + "_url", "paid" + "-card"] as const;
function fail(message: string): never { throw new WscgContractError(message); }
function need(condition: boolean, message: string): void { if (!condition) fail(message); }
export function canonicalJson(value: unknown): string {
  if (value === null) return "null";
  if (typeof value === "number") { need(Number.isFinite(value), "canonicalJson: non-finite number"); return JSON.stringify(value); }
  if (typeof value === "string" || typeof value === "boolean") return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(canonicalJson).join(",")}]`;
  if (typeof value !== "object") return fail(`canonicalJson: unsupported type ${typeof value}`);
  const record = value as Record<string, unknown>;
  return `{${Object.keys(record).sort().map((key) => `${JSON.stringify(key)}:${canonicalJson(record[key])}`).join(",")}}`;
}
export function assertNoForbiddenPurchaseLinks(text: string): void {
  need(typeof text === "string", "assertNoForbiddenPurchaseLinks: text must be a string");
  const lower = text.toLowerCase();
  for (const token of FORBIDDEN_LINK_TOKENS) need(!lower.includes(token), `forbidden purchase link token detected: ${token}`);
}
function assertVector(value: unknown, label: string, length = 3): void {
  need(Array.isArray(value) && value.length === length, `${label}: expected length ${length}`);
  for (let i = 0; i < length; i += 1) {
    const entry = (value as unknown[])[i];
    need(typeof entry === "number" && Number.isFinite(entry) && !Object.is(entry, -0), `${label}[${i}]: finite non-negative-zero required`);
  }
}
function det3(m: Mat3): number { return m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]); }
function orthogonalityError(m: Mat3): number {
  let sum = 0;
  for (let i = 0; i < 3; i += 1) for (let j = 0; j < 3; j += 1) {
    const d = m[0][i] * m[0][j] + m[1][i] * m[1][j] + m[2][i] * m[2][j] - (i === j ? 1 : 0);
    sum += d * d;
  }
  return Math.sqrt(sum);
}
function matVec(m: Mat3, v: Vec3): Vec3 { return [m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2], m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2], m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2]]; }
function assertFrameGeometry(fixture: WscgExplorerFixture): void {
  need(!!fixture && typeof fixture === "object", "fixture: expected object"); need(fixture.frame_count === WSCG_FRAME_COUNT, `frame_count: expected ${WSCG_FRAME_COUNT}`);
  need(Array.isArray(fixture.frames) && fixture.frames.length === WSCG_FRAME_COUNT, `frames: expected length ${WSCG_FRAME_COUNT}`);
  assertVector(fixture.time_s, "time_s", WSCG_FRAME_COUNT); assertVector(fixture.velocity_m_s, "velocity_m_s", WSCG_FRAME_COUNT);
  for (let k = 1; k < WSCG_FRAME_COUNT; k += 1) need(fixture.time_s[k - 1] < fixture.time_s[k], `time_s: not strictly increasing at ${k}`);
  fixture.frames.forEach((frame, index) => {
    need(Array.isArray(frame.rotation_matrix) && frame.rotation_matrix.length === 3, `frames[${index}].rotation_matrix: expected 3x3`);
    frame.rotation_matrix.forEach((row, r) => assertVector(row, `frames[${index}].rotation_matrix[${r}]`));
    (["base", "ztcf", "zvcf", "left_hand", "right_hand"] as const).forEach((key) => assertVector(frame[key], `frames[${index}].${key}`));
  });
}
export function validateWscgFixtureAndManifest(fixture: WscgExplorerFixture, manifest: WscgManifest): ValidatedWscgFixture {
  need(!!manifest && typeof manifest === "object", "manifest: expected object"); need(manifest.frame_count === WSCG_FRAME_COUNT, "manifest.frame_count: expected 141");
  need(/^[0-9a-f]{64}$/.test(manifest.payload_sha256), "manifest.payload_sha256: invalid digest"); need(manifest.dataset === "A1" && fixture.dataset === "A1", "dataset: A1 is required");
  assertFrameGeometry(fixture);
  const fixtureJson = canonicalJson(fixture);
  need(createHash("sha256").update(fixtureJson, "utf8").digest("hex") === manifest.payload_sha256, "SHA-256 mismatch: fixture payload differs from manifest");
  assertNoForbiddenPurchaseLinks(fixtureJson); assertNoForbiddenPurchaseLinks(canonicalJson(manifest));
  let detMaxErr = 0; let orthMaxErr = 0; let deltaMax = 0;
  for (const frame of fixture.frames) {
    detMaxErr = Math.max(detMaxErr, Math.abs(det3(frame.rotation_matrix) - 1));
    orthMaxErr = Math.max(orthMaxErr, orthogonalityError(frame.rotation_matrix));
    for (let axis = 0; axis < 3; axis += 1) deltaMax = Math.max(deltaMax, Math.abs(frame.base[axis] - frame.ztcf[axis]));
  }
  need(detMaxErr <= WSCG_PINS.det_r_max_err, `det(R): max error ${detMaxErr} exceeds 1e-12`); need(orthMaxErr <= WSCG_PINS.orthogonality_max_err, `orthogonality: max error ${orthMaxErr} exceeds 1e-12`);
  const targetIndex = fixture.target_frame_index; need(Number.isInteger(targetIndex) && targetIndex >= 0 && targetIndex < WSCG_FRAME_COUNT, "target_frame_index: out of range");
  assertVector(fixture.targetward_e_hat, "targetward_e_hat"); const eHat = fixture.targetward_e_hat;
  need(Math.abs(Math.hypot(eHat[0], eHat[1], eHat[2]) - 1) <= WSCG_PINS.targetward_unit_err, "targetward_e_hat: not unit length");
  const targetwardDot = matVec(fixture.frames[targetIndex].rotation_matrix, eHat)[0]; need(targetwardDot > 0, "targetward orientation: (R_target * e_hat) . x_hat <= 0");
  need(deltaMax <= WSCG_PINS.delta_max, `closure: delta_max ${deltaMax} exceeds 1.3e-13 N*m`);
  const declaredDelta = fixture.ci_metrics.delta_max;
  need(declaredDelta <= WSCG_PINS.delta_max, "ci_metrics.delta_max: exceeds 1.3e-13 N*m"); need(Math.abs(declaredDelta - deltaMax) <= 1e-15, "ci_metrics.delta_max: disagrees with frames");
  const velocity = fixture.velocity_m_s; const rms = Math.sqrt(velocity.reduce((acc, value) => acc + value * value, 0) / velocity.length);
  need(Math.abs(rms - WSCG_PINS.rms_velocity_m_s) <= WSCG_PINS.rms_velocity_tol, `rms_velocity_m_s: ${rms} outside 0.39 +/- 0.005`);
  need(Math.abs(fixture.ci_metrics.rms_velocity_m_s - rms) <= 1e-12, "ci_metrics.rms_velocity_m_s: disagrees with velocity_m_s");
  need(fixture.zvcf_mode === "pointwise_drift_plus_control", "zvcf_mode: expected pointwise drift + control"); const zvcfLabel = fixture.zvcf_label.toLowerCase();
  need(zvcfLabel.includes("pointwise drift + control") && zvcfLabel.includes("no integrated trajectory"), "zvcf_label: must state pointwise DRIFT + CONTROL and no integrated trajectory");
  need(fixture.quiver_fixed_scale === true && fixture.quiver_scale > 0, "quiver: fixed-scale MATLAB quivers required"); need(Array.isArray(fixture.walkthrough) && fixture.walkthrough.length > 0, "walkthrough: empty");
  need(typeof fixture.approved_caption === "string" && fixture.approved_caption.length > 0, "approved_caption: empty");
  return { fixture, manifest, ci_pins: { det_r_max_err: detMaxErr, orthogonality_max_err: orthMaxErr, targetward_dot: targetwardDot, delta_max: deltaMax, rms_velocity_m_s: rms } };
}
function pushVec3(target: Float64Array, index: number, values: Vec3): void {
  for (let axis = 0; axis < 3; axis += 1) {
    const v = values[axis];
    need(Number.isFinite(v), `frame ${index} axis ${axis}: non-finite`); target[index * 3 + axis] = v === 0 ? 0 : v;
  }
}
export function getReferenceFrameArrays(fixture: WscgExplorerFixture): ReferenceFrameArrays {
  assertFrameGeometry(fixture); const ztcf = new Float64Array(WSCG_FRAME_COUNT * 3); const zvcf = new Float64Array(WSCG_FRAME_COUNT * 3);
  fixture.frames.forEach((frame, index) => { pushVec3(ztcf, index, frame.ztcf); pushVec3(zvcf, index, frame.zvcf); });
  return { ztcf, zvcf };
}
export function computeHandMidpointTrace(fixture: WscgExplorerFixture): Float64Array {
  assertFrameGeometry(fixture); const trace = new Float64Array(WSCG_FRAME_COUNT * 3);
  fixture.frames.forEach((frame, index) => { pushVec3(trace, index, [0, 1, 2].map((axis) => (frame.left_hand[axis] + frame.right_hand[axis]) / 2) as Vec3); });
  return trace;
}
export function computeNetWrench(fixture: WscgExplorerFixture): Float64Array {
  assertFrameGeometry(fixture); const net = new Float64Array(WSCG_FRAME_COUNT * 3);
  fixture.frames.forEach((frame, index) => { pushVec3(net, index, [0, 1, 2].map((axis) => frame.ztcf[axis] + frame.zvcf[axis]) as Vec3); });
  return net;
}
