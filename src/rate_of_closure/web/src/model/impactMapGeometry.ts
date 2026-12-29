/**
 * Rigid-club geometry for the impact-map port: target frame, club-face spec,
 * the 12-DoF club state and the ball-plane event.
 *
 * Mirrors UpstreamDrift `impact_parameters.target_frame` /
 * `adapters.club_face` / `loop_nullspace.impact_outcome_map` state objects.
 */

import { binaryScale, compensatedCross } from "./compensatedGeometry";
import {
  add,
  cross,
  dot,
  finiteVec3,
  finiteVector,
  matMul,
  matVec,
  norm,
  requireRotation,
  scale,
  unitVec3,
  type Matrix,
  type Vec3,
} from "./impactMapMath";
import { expSo3 } from "./impactMapMath";

/** State coordinates: x = (dp, dtheta, dv, dw). */
export const STATE_DIM = 12;

export interface TargetFrameOptions {
  targetDir?: Vec3;
  up?: Vec3;
  ballM?: Vec3;
  handedness?: "right" | "left";
  groundHeightM?: number;
}

/** Target-line frame: xT = target, zT = up, yT = zT x xT (left, right-hander). */
export class TargetFrame {
  readonly targetDir: Vec3;
  readonly up: Vec3;
  readonly ballM: Vec3;
  readonly handedness: "right" | "left";
  readonly groundHeightM: number;

  constructor(options: TargetFrameOptions = {}) {
    this.targetDir = unitVec3(options.targetDir ?? [0, -1, 0], "targetDir");
    this.up = unitVec3(options.up ?? [0, 0, 1], "up");
    if (Math.abs(dot(this.targetDir, this.up)) > 1e-9) {
      throw new RangeError("targetDir must be horizontal (orthogonal to up)");
    }
    this.ballM = finiteVec3(options.ballM ?? [0, 0, 0], "ballM");
    this.handedness = options.handedness ?? "right";
    if (this.handedness !== "right" && this.handedness !== "left") {
      throw new RangeError("handedness must be 'right' or 'left'");
    }
    this.groundHeightM = options.groundHeightM ?? 0;
    if (!Number.isFinite(this.groundHeightM)) {
      throw new RangeError("groundHeightM must be finite");
    }
  }

  get xT(): Vec3 { return [...this.targetDir] as Vec3; }
  get zT(): Vec3 { return [...this.up] as Vec3; }
  get yT(): Vec3 { return cross(this.zT, this.xT); }
  get lateralSign(): number { return this.handedness === "right" ? 1 : -1; }

  /** `(v.xT, v.yT, v.zT)` of a world-frame vector. */
  components(vector: readonly number[]): Vec3 {
    const v = finiteVec3(vector, "vector");
    return [dot(v, this.xT), dot(v, this.yT), dot(v, this.zT)];
  }
}

export const DEFAULT_TARGET_FRAME = new TargetFrame();

export interface ClubFaceSpecOptions {
  faceCenterBodyM?: Vec3;
  normalBody?: Vec3;
  toeBody?: Vec3;
  gripBody?: Vec3;
}

/** Face centre and orthonormal face axes in the club body frame. */
export class ClubFaceSpec {
  readonly faceCenterBodyM: Vec3;
  readonly normalBody: Vec3;
  readonly toeBody: Vec3;
  readonly gripBody: Vec3;

  constructor(options: ClubFaceSpecOptions = {}) {
    this.faceCenterBodyM = finiteVec3(
      options.faceCenterBodyM ?? [0, 0, 0], "faceCenterBodyM",
    );
    this.normalBody = unitVec3(options.normalBody ?? [1, 0, 0], "normalBody");
    this.toeBody = unitVec3(options.toeBody ?? [0, 0, -1], "toeBody");
    this.gripBody = unitVec3(options.gripBody ?? [0, -1, 0], "gripBody");
    if (Math.abs(dot(this.normalBody, this.toeBody)) > 1e-9) {
      throw new RangeError("toeBody must be orthogonal to normalBody");
    }
    if (Math.abs(dot(this.normalBody, this.gripBody)) > 1e-9 ||
        Math.abs(dot(this.toeBody, this.gripBody)) > 1e-9) {
      throw new RangeError("gripBody must be orthogonal to normalBody and toeBody");
    }
  }

  /** Unit (normal, toe, grip) in body coordinates. */
  axes(): [Vec3, Vec3, Vec3] {
    return [
      [...this.normalBody] as Vec3,
      [...this.toeBody] as Vec3,
      [...this.gripBody] as Vec3,
    ];
  }
}

export const NATIVE_CLUB_FACE = new ClubFaceSpec();

export interface RigidClubStateOptions {
  originM: Vec3;
  rotation: number[][];
  velocityMps: Vec3;
  angularVelocityRps: Vec3;
  faceSpec?: ClubFaceSpec;
  faceUnobservableReason?: string | null;
}

/** Club-body rigid state in the world frame: x = (p, dtheta, v, w). */
export class RigidClubState {
  readonly originM: Vec3;
  readonly rotation: Matrix;
  readonly velocityMps: Vec3;
  readonly angularVelocityRps: Vec3;
  readonly faceSpec: ClubFaceSpec;
  readonly faceUnobservableReason: string | null;

  constructor(options: RigidClubStateOptions) {
    this.originM = finiteVec3(options.originM, "originM");
    this.rotation = requireRotation(options.rotation, "rotation");
    this.velocityMps = finiteVec3(options.velocityMps, "velocityMps");
    this.angularVelocityRps = finiteVec3(
      options.angularVelocityRps, "angularVelocityRps",
    );
    this.faceSpec = options.faceSpec ?? NATIVE_CLUB_FACE;
    this.faceUnobservableReason = options.faceUnobservableReason ?? null;
  }

  /** World-frame vector from the body origin to the face centre. */
  faceOffsetM(): Vec3 {
    return matVec(this.rotation, this.faceSpec.faceCenterBodyM) as Vec3;
  }

  /** State moved by `dx = (dp, dtheta, dv, dw)` (a 12-vector). */
  retract(dx: readonly number[]): RigidClubState {
    const delta = finiteVector(dx, "dx", STATE_DIM);
    return new RigidClubState({
      originM: add(this.originM, delta.slice(0, 3)) as Vec3,
      rotation: matMul(expSo3(delta.slice(3, 6)), this.rotation),
      velocityMps: add(this.velocityMps, delta.slice(6, 9)) as Vec3,
      angularVelocityRps: add(this.angularVelocityRps, delta.slice(9, 12)) as Vec3,
      faceSpec: this.faceSpec,
      faceUnobservableReason: this.faceUnobservableReason,
    });
  }
}

const FRACTION_BITS = 52;
const IMPLICIT_BIT = 1n << BigInt(FRACTION_BITS);
const UNIT_EXPONENT = -1074; // Number.MIN_VALUE = 2^-1074 metres for positions.

/** Exact signed count of the smallest binary64 unit, including subnormals. */
function binaryUnits(value: number): bigint {
  if (!Number.isFinite(value)) throw new RangeError("plane distance needs finite geometry");
  const view = new DataView(new ArrayBuffer(8));
  view.setFloat64(0, Math.abs(value));
  const bits = view.getBigUint64(0);
  const exponent = bits >> BigInt(FRACTION_BITS);
  const fraction = bits & (IMPLICIT_BIT - 1n);
  const units = exponent === 0n ? fraction : (IMPLICIT_BIT + fraction) << (exponent - 1n);
  return value < 0 ? -units : units;
}

/** Round the exact dot product once, using ties to even for normal and subnormal gaps. */
function roundedDistance(product: bigint): number {
  if (product === 0n) return 0;
  const magnitude = product < 0n ? -product : product;
  // Products use units of 2^-2148. The last retained bit must
  // represent at least Number.MIN_VALUE, even for a near-zero plane gap.
  const shift = Math.max(-UNIT_EXPONENT, magnitude.toString(2).length - (FRACTION_BITS + 1));
  const discarded = BigInt(shift);
  let significand = magnitude >> discarded;
  const remainder = magnitude - (significand << discarded);
  const halfway = 1n << (discarded - 1n);
  if (remainder > halfway || (remainder === halfway && significand % 2n !== 0n)) {
    significand += 1n;
  }
  const distance = Number(significand) * 2 ** (shift + 2 * UNIT_EXPONENT);
  if (!Number.isFinite(distance)) throw new RangeError("plane distance must be finite");
  return product < 0n ? -distance : distance;
}

/** Event `g = normal . (face centre - point) = 0`: face centre at the ball plane. */
export class BallPlaneEvent {
  readonly pointM: Vec3;
  readonly normal: Vec3;

  constructor(pointM: Vec3, normal: Vec3) {
    this.pointM = finiteVec3(pointM, "pointM");
    this.normal = unitVec3(normal, "normal");
  }

  /** Signed face-centre distance (metres). Reject nonfinite geometry or overflow. */
  value(state: RigidClubState): number {
    // Forming the absolute face position can round a contact across the
    // tolerance. Keep all three components exact until after projection.
    const offset = state.faceOffsetM();
    const product = this.normal.reduce((sum, component, index) => {
      const displacement = binaryUnits(state.originM[index]) - binaryUnits(this.pointM[index])
        + binaryUnits(offset[index]);
      return sum + binaryUnits(component) * displacement;
    }, 0n);
    return roundedDistance(product);
  }

  /** `g_x` in state coordinates: `(n, r x n, 0, 0)`. */
  gradient(state: RigidClubState): number[] {
    return [
      ...this.normal,
      ...cross(state.faceOffsetM(), this.normal),
      ...new Array(6).fill(0),
    ];
  }
}

/** Flow `f = (v, w, 0, 0)` of a constant-twist rigid body (declared model). */
export function constantTwistFlow(state: RigidClubState): number[] {
  return [...state.velocityMps, ...state.angularVelocityRps, ...new Array(6).fill(0)];
}

/** Exact constant-twist state `dt` later (matches `constantTwistFlow`). */
export function advanceConstantTwist(state: RigidClubState, dt: number): RigidClubState {
  if (!Number.isFinite(dt)) throw new RangeError("dt must be finite");
  return new RigidClubState({
    originM: add(state.originM, scale(state.velocityMps, dt)) as Vec3,
    rotation: matMul(expSo3(scale(state.angularVelocityRps, dt)), state.rotation),
    velocityMps: state.velocityMps,
    angularVelocityRps: state.angularVelocityRps,
    faceSpec: state.faceSpec,
    faceUnobservableReason: state.faceUnobservableReason,
  });
}

function binaryScaled(vector: readonly number[]): Vec3 {
  // A power of two keeps the original significands and bounds the splitter.
  const divisor = binaryScale(vector);
  return vector.map((entry) => entry / divisor) as Vec3;
}

/** Spin-loft angle and oriented plane for a differentiable impact map. */
export function spinLoftGeometry(velocity: readonly number[], normal: readonly number[]) {
  const travel = unitVec3(velocity, "face velocity");
  const face = unitVec3(normal, "face normal");
  // The sine remains resolved even when the cosine rounds to ±1.
  // Form both arguments before rounding either vector to unit length.
  const scaledVelocity = binaryScaled(velocity);
  const scaledNormal = binaryScaled(normal);
  const plane = compensatedCross(scaledVelocity, scaledNormal);
  const peak = Math.max(...plane.map(Math.abs));
  if (peak === 0) {
    throw new RangeError("spin loft has no unique derivative for collinear velocity and normal");
  }
  // Scale first so a subnormal sine never needs a representable reciprocal.
  const axis = unitVec3(plane.map((entry) => entry / peak), "spin loft axis");
  const angleRad = Math.atan2(norm(plane), dot(scaledVelocity, scaledNormal));
  return { travel, face, axis, angleRad };
}
