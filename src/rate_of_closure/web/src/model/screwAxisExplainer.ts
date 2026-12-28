/**
 * Screw Axis Lab explainer geometry (#6393): the deferred interactive half.
 *
 * The screw decomposition itself lives in `screwAxisKernel`; this module adds
 * only what the explainer needs to stay honest about it: the body-point tracer
 * that draws the prescribed trochoid family the Python reference's
 * `analyze_body_point_path` classifies (the kernel defers the Lab UI step), the
 * frozen-screw path offered as a contrast, the finite helical axis over a
 * chosen interval, and the fixed scripted presets. The finite displacement uses compensated projections
 * to resolve the transverse motion near a full turn.
 */

import type { Twist6, Vec3 } from "./screwAnalysis";
import type { ComTwistResultTs } from "./screwAxisKernel";
import { finitePath, requirePathGeometry } from "./screwPathContract";
import { cross, dot, MIN_NORMAL, norm } from "./screwVectorMath";

/** Approved scripted throws (#6393 owner decision, 2026-12-20). */
export const FOOTBALL_LEAD_MPER_TURN = 1.9817;
export const FOOTBALL_OFFSET_D_M = 0.0443;
export const FRISBEE_LEAD_MPER_TURN = 0.1109;
export const FRISBEE_OFFSET_D_M = 0.2018;
export const TRACER_RADIUS_FACTORS = [0.5, 1, 1.5] as const;

/** Screw caveats live in AffineDrift; linked, never copied, so they cannot drift. */
export const AFFINEDRIFT_SCREW_CAVEATS_URL =
  "https://github.com/D-sorganization/AffineDrift/blob/main/articles/" +
  "The_Geometry_of_Motion/quarto/vol0_ch05_screw_axes.qmd";

export const SCRIPTED_IDEALISATION_LABEL =
  "Scripted constant-twist idealisation — not a measurement";

const add = (a: Vec3, b: Vec3): Vec3 => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const scale = (a: Vec3, k: number): Vec3 => [a[0] * k, a[1] * k, a[2] * k];

/**
 * One scripted throw: unit spin about +z, COM offset `d` perpendicular to it,
 * axial slip derived from the approved lead in m/turn.
 *
 * Precondition: `offsetM > 0` and `leadMPerTurn` finite — a zero offset is a
 * pure axial spin, which the Lab presets are not.
 */
function scriptedThrowTwist(offsetM: number, leadMPerTurn: number): Twist6 {
  if (!(offsetM > 0) || !Number.isFinite(leadMPerTurn)) {
    throw new RangeError("scripted preset needs a positive offset and a finite lead");
  }
  return [0, 0, 1, offsetM, 0, leadMPerTurn / (2 * Math.PI)];
}

/** Football throw as a scripted twist: spin about +z, COM offset d, approved lead. */
export function footballTwist(): Twist6 {
  return scriptedThrowTwist(FOOTBALL_OFFSET_D_M, FOOTBALL_LEAD_MPER_TURN);
}

/** Frisbee throw as a scripted twist: the same idealisation at a much wider d. */
export function frisbeeTwist(): Twist6 {
  return scriptedThrowTwist(FRISBEE_OFFSET_D_M, FRISBEE_LEAD_MPER_TURN);
}

/** The two approved throws, keyed for the Lab's preset control. */
export const SCRIPTED_PRESETS: Record<"football" | "frisbee", Twist6> = {
  football: footballTwist(),
  frisbee: frisbeeTwist(),
};

/** Unit vector perpendicular to `axisHat`; a zero axis (at rest) keeps any plane. */
function perpendicular(axisHat: Vec3): Vec3 {
  const seed: Vec3 = Math.abs(axisHat[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0];
  const raw = cross(axisHat, seed);
  return norm(raw) > 0 ? scale(raw, 1 / norm(raw)) : [1, 0, 0];
}

/**
 * `P(theta) = centre + R(theta) * start + theta * (drift + pitch * axisHat)`.
 *
 * `start` and `drift` lie perpendicular to `axisHat`, so the rotation is the
 * in-plane Rodrigues form and no axial projection is needed.
 */
function sampledPath(
  centre: Vec3, start: Vec3, axisHat: Vec3, drift: Vec3, pitch: number, samples: number,
): Vec3[] {
  const tangential = cross(axisHat, start);
  return finitePath(Array.from({ length: samples }, (_, i) => {
    const phase = (2 * Math.PI * i) / samples;
    const cos = Math.cos(phase);
    const sin = Math.sin(phase);
    return [0, 1, 2].map((axis) => centre[axis]
      + start[axis] * cos + tangential[axis] * sin
      + phase * (drift[axis] + pitch * axisHat[axis])) as Vec3;
  }));
}

function requireSampling(com: ComTwistResultTs, radiusM: number, samples: number): void {
  requirePathGeometry(com, radiusM);
  if (!Number.isInteger(samples) || samples < 2) throw new RangeError("samples must be an integer >= 2");
}

function tracerStart(com: ComTwistResultTs, radiusM: number): Vec3 {
  const { offsetDM, offsetFromComM, axisHat } = com;
  // A tiny offset can have a finite unit direction but no representable reciprocal.
  const outward = offsetDM > 0
    ? offsetFromComM.map((component) => component / offsetDM) as Vec3
    : perpendicular(axisHat);
  return scale(outward, radiusM);
}

/**
 * Prescribed trochoid of a tracer held `radiusM` from the translating axis.
 *
 * The translating axis is the centre line of a cylinder of radius `d` rolling
 * without slip at `|v_perp| = omega*d`; it passes through the COM, and the
 * instantaneous screw axis is the contact line `d` away. While the body spins
 * at `omega`, the tracer keeps its radius to that centre line and its planar
 * speed runs between `rate*|d - radiusM|` and `rate*(d + radiusM)`: curtate
 * below `d`, a cycloid that stalls at its cusp at `d`, prolate above. Its first
 * point is the material point there, so its velocity is the entered twist's.
 * The frozen-axis helix drops that translation, which is exactly why the amber
 * thread is not this path. This is a modelled illustration, not a measurement.
 *
 * Preconditions: `com` came from `analyzeComTwistChecked`, `radiusM` is finite
 * and non-negative, `samples >= 2`. Postconditions: exactly `samples` finite
 * points. Under a constant twist the path is analytic, not integrated.
 */
export function tracerPath(com: ComTwistResultTs, radiusM: number, samples = 96): Vec3[] {
  requireSampling(com, radiusM, samples);
  const axisHat = com.axisHat as Vec3;
  if (com.kind === "at-rest") return Array.from({ length: samples }, (): Vec3 => [0, 0, 0]);
  if (com.kind === "pure-translation") {
    const reach = 2 * Math.PI * Math.max(radiusM, com.offsetDM);
    return finitePath(Array.from({ length: samples }, (_, i) => scale(axisHat, reach * (i / (samples - 1)))));
  }
  const offset = com.offsetFromComM as Vec3;
  return sampledPath(
    [0, 0, 0], tracerStart(com, radiusM), axisHat, cross(offset, axisHat), com.pitchMPerRad ?? 0, samples,
  );
}

/**
 * Path the same tracer point would follow if the current screw stayed fixed:
 * a helix about the momentary axis, without the sideways drift. At
 * `radiusM == d` the point lies on the axis, so the contrast projects to a
 * dot. Offered only as a contrast.
 */
export function frozenScrewPath(com: ComTwistResultTs, radiusM: number, samples = 96): Vec3[] {
  if (com.kind !== "screw") return tracerPath(com, radiusM, samples);
  requireSampling(com, radiusM, samples);
  const axisHat = com.axisHat;
  const axisPoint = com.offsetFromComM as Vec3;
  return sampledPath(
    axisPoint, sub(tracerStart(com, radiusM), axisPoint), axisHat,
    [0, 0, 0], com.pitchMPerRad ?? 0, samples,
  );
}

/** Project points onto the plane perpendicular to `axisHat`; the view is along the spin axis. */
export function projectAcrossAxis(points: readonly Vec3[], axisHat: Vec3): Array<[number, number]> {
  const radial = perpendicular(axisHat);
  const tangential = cross(axisHat, radial);
  return points.map((point) => [dot(point, radial), dot(point, tangential)]);
}

export interface FiniteHelicalAxisTs {
  angleRad: number;
  axisHat: Vec3;
  axisPointM: Vec3;
  translationAlongAxisM: number;
  pitchMPerRad: number;
}

// Dekker's split keeps the low product bits that survive cancellation in ω × v.
const SPLITTER = 2 ** 27 + 1;
const MAX_BINARY_EXPONENT = 1023;
// Leave room for the 27-bit split and the three terms of a projection.
const SPLIT_LIMIT = 2 ** 990;
const LARGE_TRAVEL_DIVISOR = 2 ** 40;
// Lift tiny per-radian displacements until after the angular factors are applied.
const SMALL_TRAVEL_DIVISOR = 2 ** -128;

function highPart(value: number): number {
  const shifted = value * SPLITTER;
  return shifted - (shifted - value);
}

function productTail(left: number, right: number, product: number): number {
  const highLeft = highPart(left);
  const highRight = highPart(right);
  const lowLeft = left - highLeft;
  const lowRight = right - highRight;
  return ((highLeft * highRight - product + lowLeft * highRight)
    + highLeft * lowRight) + lowLeft * lowRight;
}

function determinant(topLeft: number, topRight: number, bottomLeft: number, bottomRight: number): number {
  const positive = topLeft * bottomRight;
  const negative = topRight * bottomLeft;
  return (positive - negative)
    + (productTail(topLeft, bottomRight, positive) - productTail(topRight, bottomLeft, negative));
}

function compensatedDot(spin: Vec3, travel: Vec3): number {
  let sum = 0;
  let tail = 0;
  for (const [index, component] of spin.entries()) {
    const product = component * travel[index];
    const next = sum + product;
    const roundedProduct = next - sum;
    tail += (sum - (next - roundedProduct)) + (product - roundedProduct);
    tail += productTail(component, travel[index], product);
    sum = next;
  }
  return sum + tail;
}

function travelDivisor(velocity: Vec3, spinScale: number): number {
  const maximum = Math.max(...velocity.map(Math.abs));
  if (maximum / spinScale > SPLIT_LIMIT) return LARGE_TRAVEL_DIVISOR;
  if (maximum > 0 && maximum / spinScale < MIN_NORMAL) return SMALL_TRAVEL_DIVISOR;
  return 1;
}

/** Form the offset and pitch per radian before the interval can erase them. */
function finiteAxisBasis(omega: Vec3, velocity: Vec3) {
  // Exact binary rescaling protects both the product split and the squared norm.
  const exponent = Math.floor(Math.log2(Math.max(...omega.map(Math.abs))));
  if (exponent === -Infinity) throw new RangeError("pure translation has no finite helical axis");
  const spinScale = 2 ** Math.min(MAX_BINARY_EXPONENT, exponent);
  // Keep a common scale so a large transverse speed cannot erase a small advance.
  const divisor = travelDivisor(velocity, spinScale);
  const spin = omega.map((value) => value / spinScale) as Vec3;
  const travel = velocity.map((value) => value / (spinScale * divisor)) as Vec3;
  const [wx, wy, wz] = spin;
  const [vx, vy, vz] = travel;
  const squared = dot(spin, spin);
  const ratio = (value: number) => value / squared;
  const offset: Vec3 = [
    ratio(determinant(wy, wz, vy, vz)),
    ratio(determinant(wz, wx, vz, vx)),
    ratio(determinant(wx, wy, vx, vy)),
  ];
  const scaledRate = norm(spin);
  const axisHat = scale(spin, 1 / scaledRate);
  return { offset, pitch: ratio(compensatedDot(spin, travel)), axisHat, scaledRate, spinScale, divisor };
}

function halfAngleCotangent(angle: number): number {
  // The equivalent full-angle identity avoids halving a subnormal angle.
  if (angle < Math.PI / 2) return (angle / Math.sin(angle)) * ((1 + Math.cos(angle)) / 2);
  return (angle / 2) / Math.tan(angle / 2);
}

/**
 * Finite helical axis (Chasles) of the displacement the twist produces over
 * `deltaTimeS`, for the point at the COM.
 *
 * Preconditions: `twist` is finite and `0 < |omega| * deltaTimeS < 2*pi`. That
 * bound is deliberate: the axis point is undefined once the rotation closes,
 * so this throws instead of dividing by tan(phi/2) ~ 0.
 */
export function finiteHelicalAxis(twist: Twist6, deltaTimeS: number): FiniteHelicalAxisTs {
  if (!Number.isFinite(deltaTimeS) || deltaTimeS <= 0) throw new RangeError("deltaTimeS must be finite and > 0");
  if (!Array.isArray(twist) || twist.length !== 6 || ![...twist].every(Number.isFinite)) {
    throw new RangeError("twist must be a finite six-vector");
  }
  const omega: Vec3 = [twist[0], twist[1], twist[2]];
  const { offset, pitch, axisHat, scaledRate, spinScale, divisor } =
    finiteAxisBasis(omega, [twist[3], twist[4], twist[5]]);
  const rate = scaledRate * spinScale;
  const angle = !Number.isFinite(rate) || (rate < MIN_NORMAL && deltaTimeS > 1)
    ? scaledRate * (spinScale * deltaTimeS) : rate * deltaTimeS;
  if (!(angle < 2 * Math.PI)) throw new RangeError("interval must be shorter than one full turn");
  if (!(angle > 0)) throw new RangeError("rotation angle must be positive");
  const pitchMPerRad = pitch * divisor;
  const along = (pitch * angle) * divisor;
  // With r = ω × v / |ω|², the transverse displacement is θ (r × axisHat).
  // Subtracting the axial advance from the total first amplifies noise near 2π.
  const drift = cross(offset, axisHat);
  const halfShift = angle < MIN_NORMAL ? scale(scale(drift, angle), 0.5) : scale(drift, angle / 2);
  const axisPointM = scale(add(halfShift, scale(offset, halfAngleCotangent(angle))), divisor);
  if (![angle, along, pitchMPerRad, ...axisPointM, ...axisHat].every(Number.isFinite)) {
    throw new RangeError("finite helical axis must be finite");
  }
  return { angleRad: angle, axisHat, axisPointM, translationAlongAxisM: along, pitchMPerRad };
}

/** Scene length scale for the scale-aware thresholds, taken from the motion's own size. */
export function sceneLengthScaleM(com: ComTwistResultTs, radiusM: number): number {
  const extent = Math.max(com.offsetDM, radiusM, Math.abs(com.pitchMPerRad ?? 0));
  return extent > 0 && Number.isFinite(extent) ? extent : 1;
}
