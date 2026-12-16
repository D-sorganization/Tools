import { WscgContractError, type Vec3 } from "./contracts";

/**
 * Canonical WSCG joint tree read from the submitted Simscape XML
 * (`ZeroTorqueCFModel - Submitted Copy Do Not Change.slx`, Tools#6390 spec section 6).
 * Every constant below is an XML parameter or is derived from one; nothing is fitted
 * to archived hand, club or force data.
 */
export const WSCG_IN_M = 0.0254;
const LBM_KG = 0.45359237;
const DEG = Math.PI / 180;
const SQRT_HALF = Math.SQRT1_2;
const GRAVITY_M_S2 = 9.80665;

export const WSCG_ACTUATOR_IDS = [
  "hip", "torso", "left_scapula", "left_shoulder", "left_elbow", "left_wrist",
  "right_scapula", "right_shoulder", "right_elbow", "right_wrist",
] as const;
export type WscgActuatorId = (typeof WSCG_ACTUATOR_IDS)[number];
export const WSCG_SHAFT_HINGE_COUNT = 11;
const SHAFT_IDS = Array.from({ length: WSCG_SHAFT_HINGE_COUNT }, (_, i) => `shaft_h${i + 1}`);

export interface WscgBodySpec { name: string; mass_kg: number; com_m: number; inertia_kg_m2: number; }
export interface WscgLinkSpec {
  name: string; parent: string | null; coordinate: string; attach_m: [number, number];
  angle_offset_rad: number; bodies: WscgBodySpec[];
}
/** tau = gain * kill * (offset + slope * t - damping * omega - stiffness * theta), SI units. */
export interface WscgActuatorLaw {
  coordinate: string; offset_n_m: number; slope_n_m_per_s: number;
  damping_n_m_s_per_rad: number; stiffness_n_m_per_rad: number; xml_kill_gated: boolean;
}
export interface WscgLimitStop {
  lower_rad: number; upper_rad: number; lower_stiffness: number; upper_stiffness: number;
  lower_damping: number; upper_damping: number; lower_width_rad: number; upper_width_rad: number;
}
export interface WscgInitialTarget { position_rad: number | null; velocity_rad_s: number | null; priority: "high" | "low" | "off"; }
export interface WscgCanonicalModel {
  schema: "wscg_explorer.canonical_model.v1";
  provenance: string;
  root: { name: "pivot_mount"; fixed_to_world: true };
  plane: { e1: Vec3; e2: Vec3; normal: Vec3; base_angle_rad: number; gravity_in_plane_m_s2: [number, number]; arm_plane_height_m: number };
  coordinates: string[];
  links: WscgLinkSpec[];
  torque_gain: number;
  actuators: Record<WscgActuatorId, WscgActuatorLaw>;
  /** XML kills 8 torques; Dieter's 2026-12-15 ruling zeroes all 10 in ZTCF (spec 6.1). */
  ztcf_kills_scapulae: boolean;
  shaft: { stiffness_n_m_per_rad: number[]; damping_n_m_s_per_rad: number };
  limits: Record<string, WscgLimitStop>;
  initial: Record<string, WscgInitialTarget>;
  closure: { arm_link: string; club_link: string; club_offset_m: number };
}

const inch = (value: number): number => value * WSCG_IN_M;
const rod = (name: string, massKg: number, lengthIn: number, radiusIn: number, comIn: number): WscgBodySpec => ({
  name, mass_kg: massKg, com_m: inch(comIn),
  inertia_kg_m2: (massKg * (3 * inch(radiusIn) ** 2 + inch(lengthIn) ** 2)) / 12,
});
const polar = (name: string, massKg: number, radiusIn: number, factor: number): WscgBodySpec => ({
  name, mass_kg: massKg, com_m: 0, inertia_kg_m2: factor * massKg * inch(radiusIn) ** 2,
});
const ARM_KG = 5 * LBM_KG;
const NECK_KG = Math.PI * inch(2) ** 2 * inch(10) * 1000;
const SEG_KG = 0.006;

function shaftLinks(): WscgLinkSpec[] {
  return SHAFT_IDS.map((coordinate, i) => {
    const bodies = [rod(`shaft_seg${i + 2}`, SEG_KG, 3.5, 0.75, 1.75)];
    if (i === WSCG_SHAFT_HINGE_COUNT - 1) bodies.push({ ...polar("clubhead", 0.25, 3, 0.4), com_m: inch(3.5) });
    return {
      name: `shaft_seg${i + 2}`, parent: i === 0 ? "grip" : `shaft_seg${i + 1}`, coordinate,
      attach_m: [inch(i === 0 ? 6.25 : 3.5), 0], angle_offset_rad: 0, bodies,
    };
  });
}

function armLinks(side: "left" | "right"): WscgLinkSpec[] {
  return [
    { name: `${side}_girdle`, parent: "torso", coordinate: `${side}_scapula`, attach_m: [0, inch(2)],
      angle_offset_rad: side === "right" ? Math.PI : 0, bodies: [rod(`${side}_girdle`, 10, 10, 3, 5)] },
    { name: `${side}_upper_arm`, parent: `${side}_girdle`, coordinate: `${side}_shoulder`, attach_m: [inch(10), 0],
      angle_offset_rad: 0, bodies: [rod(`${side}_upper_arm`, ARM_KG, 12, 1.75, 6)] },
    { name: `${side}_forearm`, parent: `${side}_upper_arm`, coordinate: `${side}_elbow`, attach_m: [inch(12), 0],
      angle_offset_rad: 0, bodies: [rod(`${side}_forearm`, ARM_KG, 14, 1.75, 7)] },
  ];
}

const law = (coordinate: string, offset: number, slope: number, damping: number, stiffness: number, gated = true): WscgActuatorLaw => ({
  coordinate, offset_n_m: offset, slope_n_m_per_s: slope, damping_n_m_s_per_rad: damping,
  stiffness_n_m_per_rad: stiffness, xml_kill_gated: gated,
});
const target = (deg: number | null, degPerS: number | null, priority: WscgInitialTarget["priority"]): WscgInitialTarget => ({
  position_rad: deg === null ? null : deg * DEG, velocity_rad_s: degPerS === null ? null : degPerS * DEG, priority,
});

export const WSCG_CANONICAL_MODEL: WscgCanonicalModel = {
  schema: "wscg_explorer.canonical_model.v1",
  provenance: "Submitted WSCG ZeroTorqueCFModel XML (system_root, 1897, 841, 2620, 1644, 1754, 475, 598); Tools#6390 spec section 6.",
  root: { name: "pivot_mount", fixed_to_world: true },
  plane: {
    e1: [1, 0, 0], e2: [0, SQRT_HALF, SQRT_HALF], normal: [0, -SQRT_HALF, SQRT_HALF],
    base_angle_rad: -90 * DEG, gravity_in_plane_m_s2: [0, -GRAVITY_M_S2 * SQRT_HALF], arm_plane_height_m: inch(30),
  },
  coordinates: ["hip", "torso", "left_scapula", "left_shoulder", "left_elbow", "left_wrist", ...SHAFT_IDS,
    "right_scapula", "right_shoulder", "right_elbow", "right_wrist"],
  links: [
    { name: "hip", parent: null, coordinate: "hip", attach_m: [0, 0], angle_offset_rad: 0, bodies: [polar("hip_cylinder", 20, 6, 0.5)] },
    { name: "torso", parent: "hip", coordinate: "torso", attach_m: [0, 0], angle_offset_rad: 0,
      bodies: [polar("torso_cylinder", 20, 6, 0.5), polar("head", 11 * LBM_KG, 5, 0.4), polar("neck", NECK_KG, 2, 0.5)] },
    ...armLinks("left"),
    { name: "grip", parent: "left_forearm", coordinate: "left_wrist", attach_m: [inch(14), 0], angle_offset_rad: 0,
      bodies: [rod("grip_butt", 0.01, 2, 0.75, -1), rod("grip_left", 0.01, 1.5, 0.75, 0.75),
        rod("grip_right", 0.01, 1.5, 0.75, 2.25), rod("shaft_seg1", SEG_KG, 3.25, 0.75, 4.625)] },
    ...shaftLinks(),
    ...armLinks("right"),
    { name: "right_hand", parent: "right_forearm", coordinate: "right_wrist", attach_m: [inch(14), 0], angle_offset_rad: 0, bodies: [] },
  ],
  torque_gain: 1.4,
  actuators: {
    hip: law("hip", 245, -450, 0.25, 0), torso: law("torso", 195, -200, 0.5, 20),
    left_scapula: law("left_scapula", 0, 0, 100, 80, false), right_scapula: law("right_scapula", 0, 0, 100, 80, false),
    left_shoulder: law("left_shoulder", 25, 0, 0, 0), left_elbow: law("left_elbow", 12, 0, 0, 0),
    left_wrist: law("left_wrist", 12, -30, 1.2, 0), right_shoulder: law("right_shoulder", -45, -80, 0, 0),
    right_elbow: law("right_elbow", 32, -60, 3.5, 0), right_wrist: law("right_wrist", 0, -5, 0, 0),
  },
  ztcf_kills_scapulae: true,
  shaft: { stiffness_n_m_per_rad: [1500, 1500, 1500, 900, 900, 900, 900, 900, 150, 150, 150], damping_n_m_s_per_rad: 2.865 },
  limits: {
    torso: { lower_rad: -65 * DEG, upper_rad: 65 * DEG, lower_stiffness: 4 / DEG, upper_stiffness: 4 / DEG,
      lower_damping: 0.1 / DEG, upper_damping: 0.1 / DEG, lower_width_rad: 10 * DEG, upper_width_rad: 10 * DEG },
    left_elbow: { lower_rad: -20 * DEG, upper_rad: 20 * DEG, lower_stiffness: 1 / DEG, upper_stiffness: 1e3 / DEG,
      lower_damping: 0, upper_damping: 10 / DEG, lower_width_rad: 0.1 * DEG, upper_width_rad: 0.1 * DEG },
  },
  initial: {
    hip: target(50, -200, "high"), torso: target(-65, -50, "low"),
    left_scapula: target(0, 0, "high"), left_shoulder: target(-130, 0, "high"), left_elbow: target(0, 0, "high"),
    left_wrist: target(-90, 0, "high"), right_scapula: target(0, 0, "high"), right_shoulder: target(120, 0, "low"),
    right_elbow: target(null, 0, "off"), right_wrist: target(null, null, "off"),
    ...Object.fromEntries(SHAFT_IDS.map((id) => [id, target(-1, 0, "high")])),
  },
  closure: { arm_link: "right_hand", club_link: "grip", club_offset_m: inch(3) },
};

function need(condition: boolean, message: string): void {
  if (!condition) throw new WscgContractError(`canonical model: ${message}`);
}
const finite = (value: number): boolean => typeof value === "number" && Number.isFinite(value);

function validateActuators(model: WscgCanonicalModel): void {
  const keys = Object.keys(model.actuators ?? {}).sort();
  need(keys.length === WSCG_ACTUATOR_IDS.length && [...WSCG_ACTUATOR_IDS].sort().every((id, i) => keys[i] === id),
    "exactly the 10 XML torque actuators are required");
  const used = new Set<string>();
  for (const id of WSCG_ACTUATOR_IDS) {
    const actuator = model.actuators[id];
    need(model.coordinates.includes(actuator.coordinate), `${id}: unknown coordinate`);
    need(!actuator.coordinate.startsWith("shaft"), `${id}: shaft flex hinges carry no torque actuator`);
    need(!used.has(actuator.coordinate), `${id}: coordinate actuated twice`);
    used.add(actuator.coordinate);
    need([actuator.offset_n_m, actuator.slope_n_m_per_s, actuator.damping_n_m_s_per_rad, actuator.stiffness_n_m_per_rad].every(finite), `${id}: finite law`);
  }
}

function validateLinks(model: WscgCanonicalModel): void {
  const seen = new Set<string>();
  const coordinatesUsed = new Set<string>();
  for (const link of model.links) {
    need(link.parent === null ? link.name === "hip" : seen.has(link.parent), `${link.name}: parent must precede child`);
    need(model.coordinates.includes(link.coordinate) && !coordinatesUsed.has(link.coordinate), `${link.name}: coordinate`);
    need(link.attach_m.every(finite) && finite(link.angle_offset_rad), `${link.name}: finite geometry`);
    for (const body of link.bodies) need(body.mass_kg >= 0 && finite(body.com_m) && body.inertia_kg_m2 >= 0, `${body.name}: mass properties`);
    seen.add(link.name);
    coordinatesUsed.add(link.coordinate);
  }
  need(coordinatesUsed.size === model.coordinates.length, "every coordinate needs exactly one link");
  need(seen.has(model.closure.arm_link) && seen.has(model.closure.club_link), "closure links");
}

/** Design-by-contract gate for the canonical tree. Throws WscgContractError on any violation. */
export function validateCanonicalModel(model: WscgCanonicalModel): void {
  need(!!model && model.schema === "wscg_explorer.canonical_model.v1", "unsupported schema");
  need(model.root?.name === "pivot_mount" && model.root.fixed_to_world === true, "pivot mount must be fixed to world");
  need(new Set(model.coordinates).size === model.coordinates.length && model.coordinates.length === 21, "21 unique coordinates");
  validateActuators(model);
  need(model.shaft.stiffness_n_m_per_rad.length === WSCG_SHAFT_HINGE_COUNT && model.shaft.stiffness_n_m_per_rad.every((k) => k > 0 && finite(k)), "11 shaft springs");
  need(model.shaft.damping_n_m_s_per_rad >= 0, "shaft damping");
  for (const [id, stop] of Object.entries(model.limits)) need(model.coordinates.includes(id) && stop.lower_rad < stop.upper_rad, `${id}: limit order`);
  for (const id of model.coordinates) need(!!model.initial[id], `${id}: initial target`);
  validateLinks(model);
}
