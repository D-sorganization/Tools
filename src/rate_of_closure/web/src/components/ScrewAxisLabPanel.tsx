import { useMemo, useState } from "react";

import type { Twist6, Vec3 } from "../model/screwAnalysis";
import { screwAxisLabReadout, type ScrewAxisLabReadout } from "../model/screwAxisKernel";

/** Default lab twist: a 4 rad/s turn about +y with 0.125 m/rad of pitch. */
const DEFAULT_LAB_TWIST: Twist6 = [0, 4, 0, 0, 0.5, -4];
const DEFAULT_LAB_REFERENCE_M: Vec3 = [1, 0, 0];
const SCENE_EXTENT_M = 2;
const FIELDS = ["x", "y", "z"] as const;

const fmt = (value: number): string => value.toFixed(3);
const vec = (value: readonly number[]): string => `[${value.map(fmt).join(", ")}]`;

type VectorText = [string, string, string];

/** Parse one field; blank or malformed text becomes NaN so the kernel rejects it. */
const parse = (text: string): number => (text.trim() === "" ? Number.NaN : Number(text));
const toText = (value: readonly number[]): VectorText => value.map(String) as VectorText;
const toVec = (text: VectorText): Vec3 => text.map(parse) as Vec3;

function VectorInput(props: { label: string; value: VectorText; onChange: (next: VectorText) => void }) {
  return (
    <fieldset className="flex flex-wrap items-center gap-1">
      <legend className="text-slate-300">{props.label}</legend>
      {FIELDS.map((axis, index) => (
        <input
          key={axis}
          type="text"
          inputMode="decimal"
          aria-label={`${props.label} ${axis}`}
          value={props.value[index]}
          onChange={(event) => {
            const next = [...props.value] as VectorText;
            next[index] = event.target.value;
            props.onChange(next);
          }}
          className="w-20 rounded border border-slate-700 bg-slate-950 px-1 py-0.5 text-slate-100"
        />
      ))}
    </fieldset>
  );
}

function evaluate(twist: Twist6, reference: Vec3): ScrewAxisLabReadout | string {
  try {
    return screwAxisLabReadout(twist, reference, SCENE_EXTENT_M);
  } catch (error) {
    return error instanceof Error ? error.message : String(error);
  }
}

/** Screw Axis Lab v1: edit a twist and read its instantaneous screw (#6393). */
export function ScrewAxisLabPanel() {
  const [omega, setOmega] = useState<VectorText>(toText(DEFAULT_LAB_TWIST.slice(0, 3)));
  const [velocity, setVelocity] = useState<VectorText>(toText(DEFAULT_LAB_TWIST.slice(3)));
  const [reference, setReference] = useState<VectorText>(toText(DEFAULT_LAB_REFERENCE_M));
  const readout = useMemo(
    () => evaluate([...toVec(omega), ...toVec(velocity)] as Twist6, toVec(reference)),
    [omega, velocity, reference],
  );
  return (
    <section
      aria-label="Screw axis lab"
      className="space-y-2 rounded-lg border border-slate-700/80 bg-slate-950/40 p-3 text-xs leading-relaxed text-slate-400"
    >
      <p className="font-semibold text-slate-200">Screw axis lab (x target, y up, z right)</p>
      <VectorInput label="Angular velocity (rad/s)" value={omega} onChange={setOmega} />
      <VectorInput label="Reference velocity (m/s)" value={velocity} onChange={setVelocity} />
      <VectorInput label="Reference point (m)" value={reference} onChange={setReference} />
      {typeof readout === "string" ? (
        <p role="alert" className="text-rose-300">{readout}</p>
      ) : (
        <ul aria-label="Screw axis readout" className="space-y-0.5">
          <li>Motion: {readout.motion.kind}</li>
          <li>Axis direction: {vec(readout.motion.axisDirection)}</li>
          <li>Axis point: {readout.motion.axisPointM ? `${vec(readout.motion.axisPointM)} m` : "none (axis at infinity or at rest)"}</li>
          <li>Pitch: {readout.motion.pitchMPerRad === null ? "undefined" : `${fmt(readout.motion.pitchMPerRad)} m/rad`}</li>
          <li>Angular rate: {fmt(readout.motion.angularRateRadS)} rad/s · axial speed {fmt(readout.motion.axialSpeedMps)} m/s</li>
          <li>Radius to reference: {readout.motion.radiusM === null ? "none" : `${fmt(readout.motion.radiusM)} m`}</li>
          {Object.entries(readout.projections).map(([name, p]) => (
            <li key={name}>
              {name}: total {fmt(p.totalMps)} = orbital {fmt(p.orbitalMps)} + axial {fmt(p.axialMps)} m/s
            </li>
          ))}
          <li>Glyph: {readout.glyph ? (readout.glyph.handedness > 0 ? "right-handed helix" : "left-handed helix") : "no finite axis to draw"}</li>
          <li>Reconstruction residual: {readout.motion.reconstructionResidualMps.toExponential(1)} m/s</li>
        </ul>
      )}
    </section>
  );
}
