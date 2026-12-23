/**
 * Name of the path a body point is illustrated as tracing (Refs #6391).
 *
 * Web mirror of the Python reference `analyze_body_point_path` in
 * `rate_of_closure/screw_axis_kernel_ref.py`. Both languages are held to
 * `__fixtures__/screw_axis_tracer_v1.json`. `ComTwistResultTs.bodyPointCurve`
 * cannot serve here: it describes the twist alone, while curtate, cycloid and
 * prolate also depend on the tracer radius.
 */

import { DEFAULT_SCREW_THRESHOLDS, type ComTwistKindTs, type ComTwistResultTs } from "./screwAxisKernel";

export type BodyPointCurveTs = "point" | "straight-line" | "helix" | "curtate" | "cycloid" | "prolate";

export interface BodyPointPathTs {
  curve: BodyPointCurveTs;
  /** Tracer radius over the moving-axode radius; null when the axis does not translate. */
  radialRatio: number | null;
  /** Screw pitch; null for a twist that is not a screw. */
  axialRisePerRadM: number | null;
  instantaneousMotion: ComTwistKindTs | "pure-rotation";
}

const isNonNegative = (value: number): boolean => Number.isFinite(value) && value >= 0;

function requireTwistFields(com: ComTwistResultTs): void {
  const pitchFits = com.kind === "screw"
    ? com.pitchMPerRad !== null && Number.isFinite(com.pitchMPerRad)
    : com.pitchMPerRad === null && com.offsetDM === 0;
  if (!isNonNegative(com.offsetDM) || !pitchFits) {
    throw new RangeError("twist offset or pitch does not fit its kind");
  }
}

/** A fixed axis carries the point on its own helix; on the axis only the pitch moves it. */
function fixedAxisCurve(radiusM: number, pitch: number): BodyPointCurveTs {
  if (radiusM > 0) return "helix";
  return pitch === 0 ? "point" : "straight-line";
}

function translatingAxisCurve(ratio: number, epsRel: number): BodyPointCurveTs {
  if (ratio <= epsRel) return "straight-line";
  if (Math.abs(ratio - 1) <= epsRel) return "cycloid";
  return ratio < 1 ? "curtate" : "prolate";
}

/**
 * Classify the path of a point held `radiusM` from the axis.
 *
 * Preconditions: `com` came from `analyzeComTwistChecked`, `radiusM` is finite
 * and non-negative, `0 <= epsRel < 1`. Violations throw `RangeError` before any
 * branch is chosen. Postcondition: `radialRatio` is the measured `radiusM / d`
 * whenever the axis translates, even where the curve reads `straight-line`.
 */
export function analyzeBodyPointPath(
  com: ComTwistResultTs, radiusM: number, epsRel: number = DEFAULT_SCREW_THRESHOLDS.epsRel,
): BodyPointPathTs {
  if (!isNonNegative(radiusM)) throw new RangeError("tracer radius must be finite and >= 0");
  if (!isNonNegative(epsRel) || epsRel >= 1) throw new RangeError("epsRel must be in [0, 1)");
  requireTwistFields(com);
  const { kind, offsetDM: d, pitchMPerRad: pitch } = com;
  if (pitch === null) {
    const curve = kind === "at-rest" ? "point" : "straight-line";
    return { curve, radialRatio: null, axialRisePerRadM: null, instantaneousMotion: kind };
  }
  if (d === 0) {
    return {
      curve: fixedAxisCurve(radiusM, pitch), radialRatio: null, axialRisePerRadM: pitch,
      instantaneousMotion: pitch === 0 ? "pure-rotation" : kind,
    };
  }
  const ratio = radiusM / d;
  if (!Number.isFinite(ratio)) throw new RangeError("tracer radius ratio overflows float64");
  return {
    curve: translatingAxisCurve(ratio, epsRel), radialRatio: ratio, axialRisePerRadM: pitch,
    instantaneousMotion: kind,
  };
}
