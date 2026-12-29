/**
 * Plane Tilts Lab Phase 2b slice 2 (#6387, parent #6383, Panel
 * th_bba5775c13e7): strict v=1 shareable URL codec. Encoding validates
 * and throws `RangeError`; decoding never throws and falls back to the
 * frozen default with `fallbackApplied: true` and an `errorCode`.
 * `String(x)` is the shortest round-trip form, so decode is exact.
 */

import { APPROVED_VISUAL_CLUB_MESHES, type ApprovedVisualClubMesh } from "./planeTiltsLab";

const SHARE_VERSION = "1";
const HALF_PI = Math.PI / 2;
const MAX_BALL_SPEED_MPS = 150; // the Phase 2b flight tracer ceiling
const MAX_SPIN_RAD_S = 1500; // ~14 300 rpm, above any measured golf launch
/** Plain decimal or exponent notation only: no hex, Infinity, NaN or padding. */
const DECIMAL_PATTERN = /^-?(\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/;

export interface PlaneTiltsShareState {
  readonly yawDeg: number;
  readonly sideTiltDeg: number;
  readonly forwardTiltDeg: number;
  readonly ballSpeedMps: number;
  readonly launchAngleRad: number;
  readonly azimuthRad: number;
  readonly spinRadS: number;
  readonly spinAxisTiltRad: number;
  readonly clubMeshId: ApprovedVisualClubMesh["id"];
}

export type PlaneTiltsShareErrorCode =
  | "SHARE_MALFORMED" | "SHARE_MISSING_VERSION" | "SHARE_UNSUPPORTED_VERSION"
  | "SHARE_DUPLICATE_FIELD" | "SHARE_UNKNOWN_FIELD" | "SHARE_MISSING_FIELD"
  | "SHARE_INVALID_NUMBER" | "SHARE_OUT_OF_RANGE" | "SHARE_INVALID_CLUB";

export interface PlaneTiltsShareDecodeResult {
  readonly state: PlaneTiltsShareState;
  readonly fallbackApplied: boolean;
  readonly errorCode: PlaneTiltsShareErrorCode | null;
}

interface NumericField {
  readonly key: Exclude<keyof PlaneTiltsShareState, "clubMeshId">;
  readonly urlKey: string;
  /** Closed bound unless the matching `open*` flag is set. */
  readonly min: number;
  readonly max: number;
  readonly openMin?: true;
  readonly openMax?: true;
}

/** Fixed order: it defines the canonical URL. */
const NUMERIC_FIELDS: readonly NumericField[] = Object.freeze([
  { key: "yawDeg", urlKey: "yaw", min: -180, max: 180 },
  { key: "sideTiltDeg", urlKey: "side", min: -90, max: 90 },
  { key: "forwardTiltDeg", urlKey: "fwd", min: -90, max: 90 },
  { key: "ballSpeedMps", urlKey: "spd", min: 0, max: MAX_BALL_SPEED_MPS, openMin: true },
  { key: "launchAngleRad", urlKey: "la", min: -HALF_PI, max: HALF_PI, openMin: true, openMax: true },
  { key: "azimuthRad", urlKey: "az", min: -Math.PI, max: Math.PI },
  { key: "spinRadS", urlKey: "spin", min: 0, max: MAX_SPIN_RAD_S },
  { key: "spinAxisTiltRad", urlKey: "axt", min: -HALF_PI, max: HALF_PI },
] satisfies NumericField[]);
const CLUB_URL_KEY = "club";
const URL_KEYS: ReadonlySet<string> = new Set(
  ["v", ...NUMERIC_FIELDS.map((field) => field.urlKey), CLUB_URL_KEY],
);

export const DEFAULT_PLANE_TILTS_STATE: PlaneTiltsShareState = Object.freeze({
  yawDeg: 0, sideTiltDeg: 0, forwardTiltDeg: 0,
  ballSpeedMps: 65, launchAngleRad: 0.22, azimuthRad: 0,
  spinRadS: 260, spinAxisTiltRad: 0, clubMeshId: "driver-10.5",
});

class ShareDecodeError extends Error {
  constructor(readonly code: PlaneTiltsShareErrorCode) { super(code); }
}

function fail(code: PlaneTiltsShareErrorCode): never {
  throw new ShareDecodeError(code);
}

function inRange(value: number, field: NumericField): boolean {
  const aboveMin = field.openMin ? value > field.min : value >= field.min;
  const belowMax = field.openMax ? value < field.max : value <= field.max;
  return aboveMin && belowMax;
}

/** One validator for encode and decode (DRY); `readNumber` yields raw values. */
function buildState(
  readNumber: (field: NumericField) => number | undefined,
  club: unknown,
): PlaneTiltsShareState {
  const state: Record<string, unknown> = {};
  for (const field of NUMERIC_FIELDS) {
    const value = readNumber(field);
    if (value === undefined || !Number.isFinite(value)) fail("SHARE_INVALID_NUMBER");
    if (!inRange(value, field)) fail("SHARE_OUT_OF_RANGE");
    state[field.key] = value === 0 ? 0 : value; // canonical +0, never -0
  }
  if (!APPROVED_VISUAL_CLUB_MESHES.some((mesh) => mesh.id === club)) fail("SHARE_INVALID_CLUB");
  state.clubMeshId = club;
  return Object.freeze(state) as unknown as PlaneTiltsShareState;
}

/** Canonical `v=1&yaw=...&club=...` query string (no leading `?`). */
export function encodePlaneTiltsUrlV1(state: PlaneTiltsShareState): string {
  let valid: PlaneTiltsShareState;
  try {
    valid = buildState(
      (field) => (typeof state[field.key] === "number" ? state[field.key] : undefined),
      state.clubMeshId,
    );
  } catch (error) {
    if (error instanceof ShareDecodeError) {
      throw new RangeError(`invalid Plane Tilts share state: ${error.code}`);
    }
    throw error;
  }
  const pairs = NUMERIC_FIELDS.map((field) => `${field.urlKey}=${String(valid[field.key])}`);
  return [`v=${SHARE_VERSION}`, ...pairs, `${CLUB_URL_KEY}=${encodeURIComponent(valid.clubMeshId)}`]
    .join("&");
}

function decodeComponent(text: string): string {
  try { return decodeURIComponent(text.replace(/\+/g, " ")); } catch { return fail("SHARE_MALFORMED"); }
}

/** Accepts `query`, `?query` or a full URL; a `#fragment` is ignored. */
function parseQuery(input: string): Map<string, string> {
  const withoutHash = input.split("#", 1)[0];
  const query = withoutHash.slice(withoutHash.indexOf("?") + 1);
  const params = new Map<string, string>();
  for (const pair of query.split("&").filter((part) => part !== "")) {
    const separator = pair.indexOf("=");
    const key = decodeComponent(separator === -1 ? pair : pair.slice(0, separator));
    if (params.has(key)) fail("SHARE_DUPLICATE_FIELD");
    if (!URL_KEYS.has(key)) fail("SHARE_UNKNOWN_FIELD");
    params.set(key, separator === -1 ? "" : decodeComponent(pair.slice(separator + 1)));
  }
  return params;
}

function decodeState(input: string): PlaneTiltsShareState {
  const params = parseQuery(input);
  const version = params.get("v");
  if (version === undefined) fail("SHARE_MISSING_VERSION");
  if (version !== SHARE_VERSION) fail("SHARE_UNSUPPORTED_VERSION");
  for (const key of URL_KEYS) if (!params.has(key)) fail("SHARE_MISSING_FIELD");
  return buildState((field) => {
    const raw = params.get(field.urlKey) ?? "";
    const match = DECIMAL_PATTERN.exec(raw);
    if (!match) return undefined;
    const number = Number(raw);
    // A nonzero significand lost to underflow must not create a spinless launch.
    if (number === 0 && /[1-9]/.test(match[1])) return undefined;
    return number;
  }, params.get(CLUB_URL_KEY));
}

/** Decode a shared URL; total — never throws, never leaks a non-finite value. */
export function decodePlaneTiltsUrlV1(input: string): PlaneTiltsShareDecodeResult {
  try {
    return Object.freeze({ state: decodeState(input), fallbackApplied: false, errorCode: null });
  } catch (error) {
    const errorCode = error instanceof ShareDecodeError ? error.code : "SHARE_MALFORMED";
    return Object.freeze({ state: DEFAULT_PLANE_TILTS_STATE, fallbackApplied: true, errorCode });
  }
}

/** Scope the strict v1 query to the lab so other workspace links remain untouched. */
export const PLANE_TILTS_HASH = "#plane-tilts";
