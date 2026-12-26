/** Shared path preconditions from screw_axis_kernel_contract.validated_twist_state. */
import type { Vec3 } from "./screwAnalysis";
import type { ComTwistResultTs } from "./screwAxisKernel";

// Keep these three tolerances aligned with the Python reference.
const AXIS_UNIT_ATOL = 1e-12;
const AXIS_ORIGIN_ATOL_M = 1e-12;
const AXIS_ORIGIN_RTOL = 1e-12;

function finiteLength(vector: Vec3): number {
  // Read each coordinate explicitly so a sparse vector cannot pass Array.every.
  if (!Array.isArray(vector) || vector.length !== 3
    || ![vector[0], vector[1], vector[2]].every(Number.isFinite)) {
    throw new RangeError("twist geometry requires finite three-vectors");
  }
  const length = Math.hypot(...vector);
  if (!Number.isFinite(length)) throw new RangeError("twist vector length overflows float64");
  return length;
}

/** Reject inconsistent caller-built geometry before classifying or drawing a path.
 * Returns the checked radius in metres. No direction or distance is repaired.
 */
export function requirePathGeometry(twist: ComTwistResultTs, radiusM: number): number {
  if (!Number.isFinite(radiusM) || radiusM < 0) throw new RangeError("tracer radius must be finite and >= 0");
  if (!twist) throw new RangeError("missing twist");
  const { kind, pitchMPerRad: pitch, offsetDM: distance, axisHat: axis, offsetFromComM: offset } = twist;
  if (kind !== "screw" && kind !== "pure-translation" && kind !== "at-rest") {
    throw new RangeError("unknown twist kind");
  }
  const pitchFits = kind === "screw" ? Number.isFinite(pitch) : pitch === null && distance === 0;
  if (!Number.isFinite(distance) || distance < 0 || !pitchFits) {
    throw new RangeError("twist offset or pitch does not fit its kind");
  }
  const length = finiteLength(offset);
  const tolerance = AXIS_ORIGIN_ATOL_M + AXIS_ORIGIN_RTOL * Math.max(length, distance);
  if (Math.abs(length - distance) > tolerance) {
    throw new RangeError("twist offset distance disagrees with its vector");
  }
  const axisLength = finiteLength(axis);
  if (kind !== "at-rest" && Math.abs(axisLength - 1) > AXIS_UNIT_ATOL) {
    throw new RangeError("twist axis must be unit length");
  }
  if (kind === "screw") {
    const axial = axis[0] * offset[0] + axis[1] * offset[1] + axis[2] * offset[2];
    if (Math.abs(axial) > AXIS_ORIGIN_ATOL_M + AXIS_ORIGIN_RTOL * length) {
      throw new RangeError("twist offset must be perpendicular to the axis");
    }
  }
  return radiusM === 0 ? 0 : radiusM;
}

/** Require a representable path even when the twist and radius are individually finite. */
export function finitePath(points: Vec3[]): Vec3[] {
  if (points.some((point) => point.some((value) => !Number.isFinite(value)))) {
    throw new RangeError("screw path positions must be finite");
  }
  return points;
}
