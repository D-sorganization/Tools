import { describe, expect, it } from "vitest";

import numberCases from "./__fixtures__/plane_tilts_share_numbers_v1.json";
import {
  DEFAULT_PLANE_TILTS_STATE,
  decodePlaneTiltsUrlV1,
  encodePlaneTiltsUrlV1,
  type PlaneTiltsShareState,
} from "./planeTiltsShare";

const STATE: PlaneTiltsShareState = {
  yawDeg: -12.5,
  sideTiltDeg: 3.25,
  forwardTiltDeg: -7,
  ballSpeedMps: 67.1,
  launchAngleRad: 0.2134567890123,
  azimuthRad: -0.031,
  spinRadS: 271.4,
  spinAxisTiltRad: 0.0123456789,
  clubMeshId: "iron-7",
};

function expectFallback(query: string, errorCode: string): void {
  const decoded = decodePlaneTiltsUrlV1(query);
  expect(decoded.fallbackApplied).toBe(true);
  expect(decoded.errorCode).toBe(errorCode);
  expect(decoded.state).toEqual(DEFAULT_PLANE_TILTS_STATE);
}

describe("encodePlaneTiltsUrlV1 / decodePlaneTiltsUrlV1", () => {
  it.each(numberCases)("checks binary64 spin at $spin", ({ spin, error, canonical }) => {
    const base = encodePlaneTiltsUrlV1(DEFAULT_PLANE_TILTS_STATE);
    const query = base.replace("spin=260", `spin=${spin}`);
    if (error) return expectFallback(query, error);
    const decoded = decodePlaneTiltsUrlV1(query);
    expect(decoded.fallbackApplied).toBe(false);
    expect(encodePlaneTiltsUrlV1(decoded.state)).toBe(base.replace("spin=260", `spin=${canonical}`));
  });

  it("round-trips a valid v=1 state within 1e-9", () => {
    const query = encodePlaneTiltsUrlV1(STATE);
    expect(query.startsWith("v=1&")).toBe(true);
    const decoded = decodePlaneTiltsUrlV1(query);
    expect(decoded.fallbackApplied).toBe(false);
    expect(decoded.errorCode).toBeNull();
    expect(decoded.state.clubMeshId).toBe(STATE.clubMeshId);
    for (const key of Object.keys(STATE) as (keyof PlaneTiltsShareState)[]) {
      if (key === "clubMeshId") continue;
      expect(Math.abs((decoded.state[key] as number) - (STATE[key] as number)))
        .toBeLessThanOrEqual(1e-9);
    }
  });

  it("is deterministic and accepts a leading '?' or a full URL", () => {
    const query = encodePlaneTiltsUrlV1(STATE);
    expect(encodePlaneTiltsUrlV1({ ...STATE })).toBe(query);
    expect(decodePlaneTiltsUrlV1(`?${query}`).state).toEqual(STATE);
    expect(decodePlaneTiltsUrlV1(`/lab?${query}#view`).state).toEqual(STATE);
  });

  it("normalizes negative zero on encode and decode", () => {
    const query = encodePlaneTiltsUrlV1({ ...STATE, yawDeg: -0, azimuthRad: -0 });
    expect(query).not.toContain("-0&");
    const decoded = decodePlaneTiltsUrlV1(query.replace("yaw=0", "yaw=-0"));
    expect(Object.is(decoded.state.yawDeg, 0)).toBe(true);
    expect(Object.is(decoded.state.azimuthRad, 0)).toBe(true);
  });

  it("round-trips the default state", () => {
    const decoded = decodePlaneTiltsUrlV1(encodePlaneTiltsUrlV1(DEFAULT_PLANE_TILTS_STATE));
    expect(decoded).toEqual({
      state: DEFAULT_PLANE_TILTS_STATE, fallbackApplied: false, errorCode: null,
    });
  });

  it("falls back to the default state on every malformed URL without throwing", () => {
    const valid = encodePlaneTiltsUrlV1(STATE);
    expectFallback("", "SHARE_MISSING_VERSION");
    expectFallback(valid.replace("v=1", "v=2"), "SHARE_UNSUPPORTED_VERSION");
    expectFallback(valid.replace(/&spd=[^&]*/, ""), "SHARE_MISSING_FIELD");
    expectFallback(`${valid}&extra=1`, "SHARE_UNKNOWN_FIELD");
    expectFallback(`${valid}&yaw=1`, "SHARE_DUPLICATE_FIELD");
    for (const bad of ["NaN", "Infinity", "-Infinity", "0x10", "", " 1", "1e", "1,5"]) {
      expectFallback(valid.replace(/spd=[^&]*/, `spd=${encodeURIComponent(bad)}`),
        "SHARE_INVALID_NUMBER");
    }
    expectFallback(valid.replace(/spd=[^&]*/, "spd=151"), "SHARE_OUT_OF_RANGE");
    expectFallback(valid.replace(/spd=[^&]*/, "spd=0"), "SHARE_OUT_OF_RANGE");
    expectFallback(valid.replace(/la=[^&]*/, "la=1.5707963267948966"), "SHARE_OUT_OF_RANGE");
    expectFallback(valid.replace(/side=[^&]*/, "side=90.5"), "SHARE_OUT_OF_RANGE");
    expectFallback(valid.replace(/club=[^&]*/, "club=driver-head-460cc.xml"),
      "SHARE_INVALID_CLUB");
    expectFallback("%E0%A4%A", "SHARE_MALFORMED");
  });

  it("rejects invalid states on encode (Design by Contract)", () => {
    expect(() => encodePlaneTiltsUrlV1({ ...STATE, ballSpeedMps: Number.NaN }))
      .toThrow(RangeError);
    expect(() => encodePlaneTiltsUrlV1({ ...STATE, spinAxisTiltRad: 2 })).toThrow(RangeError);
    expect(() => encodePlaneTiltsUrlV1({
      ...STATE, clubMeshId: "driver-460cc-v2" as PlaneTiltsShareState["clubMeshId"],
    })).toThrow(RangeError);
  });

  it("returns frozen results so callers cannot mutate the default", () => {
    const decoded = decodePlaneTiltsUrlV1("garbage");
    expect(Object.isFrozen(decoded)).toBe(true);
    expect(Object.isFrozen(decoded.state)).toBe(true);
    expect(Object.isFrozen(DEFAULT_PLANE_TILTS_STATE)).toBe(true);
  });
});
