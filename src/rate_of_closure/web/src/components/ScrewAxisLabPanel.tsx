import { useId, useMemo, useState } from "react";

import type { Twist6, Vec3 } from "../model/screwAnalysis";
import {
  analyzeComTwistChecked,
  DEFAULT_SCREW_THRESHOLDS,
  resolveScrewThresholds,
  type ComTwistResultTs,
} from "../model/screwAxisKernel";
import {
  AFFINEDRIFT_SCREW_CAVEATS_URL,
  FOOTBALL_OFFSET_D_M,
  SCRIPTED_IDEALISATION_LABEL,
  SCRIPTED_PRESETS,
  TRACER_RADIUS_FACTORS,
  finiteHelicalAxis,
  footballTwist,
  frozenScrewPath,
  projectAcrossAxis,
  sceneLengthScaleM,
  tracerPath,
  type FiniteHelicalAxisTs,
} from "../model/screwAxisExplainer";
import { analyzeBodyPointPath, type BodyPointPathTs } from "../model/screwBodyPointPath";

const FROZEN_CAPTION = "Path this point would follow if the current screw stayed fixed";
const FIELDS = ["x", "y", "z"] as const;
const PRESET_NAMES = ["football", "frisbee"] as const;
const QUARTER_TURN_RAD = Math.PI / 2;
const STATE_LABEL: Record<ComTwistResultTs["kind"], string> = {
  screw: "screw — the body spins about a finite axis",
  "pure-translation": "pure translation — no spin, so the axis is at infinity",
  "at-rest": "at rest — no motion, so there is no axis",
};
const FIELD_CLASS = "w-20 rounded border border-slate-700 bg-slate-950 px-1 py-0.5 text-slate-100";

const fmt = (value: number, digits = 4): string => value.toFixed(digits);
const vec = (value: readonly number[]): string => `[${value.map((v) => fmt(v, 3)).join(", ")}]`;

type VectorText = [string, string, string];
type Flat = [number, number];

/** Parse one field; blank or malformed text becomes NaN so the kernel rejects it. */
const parse = (text: string): number => (text.trim() === "" ? Number.NaN : Number(text));
const toText = (value: readonly number[]): VectorText => value.map(String) as VectorText;
const toVec = (text: VectorText): Vec3 => text.map(parse) as Vec3;

function VectorInput(props: { label: string; value: VectorText; onChange: (next: VectorText) => void }) {
  return (
    <fieldset className="flex flex-wrap items-center gap-1">
      <legend className="text-slate-300">{props.label}</legend>
      {FIELDS.map((axis, index) => (
        <input key={axis} type="text" inputMode="decimal" aria-label={`${props.label} ${axis}`}
          value={props.value[index]} className={FIELD_CLASS}
          onChange={(event) => {
            const next = [...props.value] as VectorText;
            next[index] = event.target.value;
            props.onChange(next);
          }} />
      ))}
    </fieldset>
  );
}

interface SpinView {
  path: BodyPointPathTs;
  tracer: string;
  frozen: string;
  axisPoint: Flat;
  comPoint: Flat;
  radiusM: number;
  helical: FiniteHelicalAxisTs | null;
}

interface ExplainerView {
  com: ComTwistResultTs;
  spin: SpinView | null;
  lengthScaleM: number;
  epsOmegaRadS: number;
  epsVMps: number;
}

/** One square mapping, so the tracer, the helix and both markers share a scale. */
function squareMapper(points: readonly Flat[]): (point: Flat) => Flat {
  const xs = points.map((point) => point[0]);
  const ys = points.map((point) => point[1]);
  const [minX, maxX] = [Math.min(...xs), Math.max(...xs)];
  const [minY, maxY] = [Math.min(...ys), Math.max(...ys)];
  const span = Math.max(maxX - minX, maxY - minY) || 1;
  const [cx, cy] = [(minX + maxX) / 2, (minY + maxY) / 2];
  return (point) => [((point[0] - cx) / span) * 80 + 50, 50 - ((point[1] - cy) / span) * 80];
}

/** Curve name, with the radius ratio that decides it when the axis translates. */
const pathText = ({ curve, radialRatio }: BodyPointPathTs): string =>
  radialRatio === null ? curve : `${curve} (r/d = ${fmt(radialRatio, 3)})`;

const pointsAttr = (points: readonly Flat[]): string => points.map((point) => point.join(",")).join(" ");

// At d = 0 the illustration keeps the football reference radius so the helix remains visible.
const tracerRadiusM = (factor: number, offsetM: number): number =>
  factor * (offsetM > 0 ? offsetM : FOOTBALL_OFFSET_D_M);

function explain(twist: Twist6, radiusFactor: number, wantHelicalAxis: boolean): ExplainerView | string {
  try {
    const omega: Vec3 = [twist[0], twist[1], twist[2]];
    const velocity: Vec3 = [twist[3], twist[4], twist[5]];
    const first = analyzeComTwistChecked(omega, velocity);
    const radiusM = tracerRadiusM(radiusFactor, first.offsetDM);
    const lengthScaleM = sceneLengthScaleM(first, radiusM);
    const thresholds = { ...DEFAULT_SCREW_THRESHOLDS, lengthScaleM };
    const com = analyzeComTwistChecked(omega, velocity, thresholds);
    const scale = { lengthScaleM, ...resolveScrewThresholds(omega, velocity, thresholds) };
    // For translation the kernel stores the velocity direction in axisHat.
    // Neither no-spin state defines a viewing axis or a quarter-turn interval.
    if (com.kind !== "screw") return { com, ...scale, spin: null };
    const axisHat = com.axisHat as Vec3;
    const [rawAxis] = projectAcrossAxis([com.offsetFromComM as Vec3], axisHat) as Flat[];
    const rawTracer = projectAcrossAxis(tracerPath(com, radiusM), axisHat);
    const rawFrozen = projectAcrossAxis(frozenScrewPath(com, radiusM), axisHat);
    const map = squareMapper([...rawTracer, ...rawFrozen, rawAxis, [0, 0]]);
    const spin = {
      path: analyzeBodyPointPath(com, radiusM, thresholds.epsRel),
      tracer: pointsAttr(rawTracer.map(map)),
      frozen: pointsAttr(rawFrozen.map(map)),
      axisPoint: map(rawAxis),
      comPoint: map([0, 0]),
      radiusM,
      helical: wantHelicalAxis
        ? finiteHelicalAxis(twist, QUARTER_TURN_RAD / Math.hypot(...omega))
        : null,
    };
    return { com, ...scale, spin };
  } catch (error) {
    return error instanceof Error ? error.message : String(error);
  }
}

function SpinDiagram({ view, offsetDM }: { view: SpinView; offsetDM: number }) {
  const [showFrozen, setShowFrozen] = useState(false);
  const captionId = useId();
  return <>
    <svg viewBox="0 0 100 100" role="img" aria-label="Tracer path viewed along the spin axis"
      className="h-48 w-full rounded border border-slate-800 bg-slate-950">
      <polyline role="img" aria-label="Tracer path" fill="none" stroke="#38bdf8" strokeWidth="1.2" points={view.tracer} />
      {showFrozen && (
        <polyline role="img" aria-label="Frozen-screw helix" fill="none" stroke="#f59e0b" strokeDasharray="3 2"
          strokeWidth="1" points={view.frozen} />
      )}
      <circle role="img" aria-label="Instantaneous axis" r="1.6" fill="#e879f9" cx={view.axisPoint[0]} cy={view.axisPoint[1]} />
      <circle role="img" aria-label="Centre of mass" r="1.6" fill="#e2e8f0" cx={view.comPoint[0]} cy={view.comPoint[1]} />
      {offsetDM > 0 && (
        <g role="group" aria-label="Offset ruler from the COM to the axis">
          <line x1={view.comPoint[0]} y1={view.comPoint[1]}
            x2={view.axisPoint[0]} y2={view.axisPoint[1]}
            stroke="#94a3b8" strokeWidth="0.5" strokeDasharray="1.5 1.5" />
          <text x={(view.comPoint[0] + view.axisPoint[0]) / 2}
            y={(view.comPoint[1] + view.axisPoint[1]) / 2 - 2}
            fontSize="4" fill="#cbd5e1" textAnchor="middle">
            {`d = ${fmt(offsetDM)} m`}
          </text>
        </g>
      )}
    </svg>
    <div className="text-amber-300">
      <label className="flex items-center gap-1">
        <input type="checkbox" checked={showFrozen} onChange={(event) => setShowFrozen(event.target.checked)}
          aria-describedby={captionId} title={FROZEN_CAPTION} />
        Show frozen-screw helix
      </label>
      <p id={captionId}>{FROZEN_CAPTION}</p>
      {showFrozen && offsetDM > 0 && view.radiusM === offsetDM && <p>At 1d the helix projects to a dot.</p>}
    </div>
  </>;
}

function MotionReadout({ view }: { view: ExplainerView }) {
  return (
    <ul aria-label="Screw axis readout" className="space-y-0.5">
      <li>State: {STATE_LABEL[view.com.kind]}</li>
      {view.spin && <>
        <li>Instantaneous screw axis (from the velocity at the COM): {vec(view.com.axisHat)}</li>
        <li>Offset from the COM to the axis: {fmt(view.com.offsetDM)} m perpendicular — an offset, not the axis location</li>
      </>}
      <li>Pitch h: {view.com.pitchMPerRad === null ? "undefined (no spin)" : `${fmt(view.com.pitchMPerRad)} m/rad`}</li>
      <li>Lead 2*pi*h: {view.com.leadMPerTurn === null ? "undefined (no spin)" : `${fmt(view.com.leadMPerTurn)} m/turn`} — a different quantity from pitch</li>
      {view.spin ? (
        <li>Tracer at {view.com.offsetDM === 0 ? view.spin.radiusM : fmt(view.spin.radiusM)} m: {pathText(view.spin.path)} — a modelled rolling-cylinder illustration</li>
      ) : (
        <li>{view.com.kind === "at-rest" ? "The tracer is stationary." : "The tracer moves in a straight line with the COM."}</li>
      )}
      <li>
        Scale-aware thresholds at {fmt(view.lengthScaleM)} m: spin above {view.epsOmegaRadS.toExponential(1)} rad/s,
        translation above {view.epsVMps.toExponential(1)} m/s
      </li>
    </ul>
  );
}

function FiniteAxis({ helical, toggle }: { helical: FiniteHelicalAxisTs | null; toggle: () => void }) {
  return <>
    <button type="button" onClick={toggle}
      title="Show the finite helical axis of the displacement over a quarter turn"
      className="rounded border border-slate-700 bg-slate-800 px-2 py-0.5 text-slate-200">
      {helical ? "Hide" : "Show"} finite helical axis (displacement over a quarter turn)
    </button>
    {helical && (
      <ul aria-label="Finite helical axis readout" className="space-y-0.5 text-fuchsia-200/90">
        <li>Finite helical axis (from the displacement): {vec(helical.axisHat)}</li>
        <li>
          Finite axis point closest to the COM at the interval start: {vec(helical.axisPointM)} m
          — a location of the finite axis, unlike the instantaneous offset above
        </li>
        <li>
          Rotation over the interval: {fmt(helical.angleRad)} rad, advance along the axis {fmt(helical.translationAlongAxisM)} m
        </li>
      </ul>
    )}
  </>;
}

function ThrowPresets({ applyPreset }: { applyPreset: (name: (typeof PRESET_NAMES)[number]) => void }) {
  return (
    <div role="group" aria-label="Scripted throw preset" className="flex items-center gap-1">
      <span className="text-slate-300">Preset</span>
      {PRESET_NAMES.map((name) => (
        <button key={name} type="button" onClick={() => applyPreset(name)}
          title={`Load the scripted ${name} idealisation`}
          className="rounded border border-slate-700 bg-slate-800 px-2 py-0.5 text-slate-200">
          {name}
        </button>
      ))}
    </div>
  );
}

function TracerRadius({ factor, offsetM, onChange }: {
  factor: string;
  offsetM: number | null;
  onChange: (factor: string) => void;
}) {
  const fixedAxis = offsetM === 0;
  const radiusHintId = useId();
  return <>
    <label className="flex items-center gap-1 text-slate-300">
      Tracer radius
      <select aria-label="Tracer radius" disabled={offsetM === null}
        value={factor} onChange={(event) => onChange(event.target.value)}
        aria-describedby={fixedAxis ? radiusHintId : undefined}
        title={fixedAxis ? undefined : "Tracer radius as a multiple of the offset d between the COM and the axis"}
        className="rounded border border-slate-700 bg-slate-950 px-1 py-0.5 text-slate-100">
        {TRACER_RADIUS_FACTORS.map((value) => (
          <option key={value} value={String(value)}>
            {fixedAxis ? `${tracerRadiusM(value, 0)} m` : `${value}d`}
          </option>
        ))}
      </select>
    </label>
    {fixedAxis && (
      <p id={radiusHintId}>The axis passes through the COM (d = 0). Radii use the football preset’s {FOOTBALL_OFFSET_D_M} m offset.</p>
    )}
  </>;
}

/** Screw Axis Lab explainer: the instantaneous screw, honestly labelled (#6393). */
export function ScrewAxisLabPanel() {
  const [omega, setOmega] = useState<VectorText>(toText(footballTwist().slice(0, 3)));
  const [velocity, setVelocity] = useState<VectorText>(toText(footballTwist().slice(3)));
  const [factor, setFactor] = useState("1");
  const [showHelical, setShowHelical] = useState(false);
  const view = useMemo(
    () => explain([...toVec(omega), ...toVec(velocity)] as Twist6, Number(factor), showHelical),
    [omega, velocity, factor, showHelical],
  );
  const applyPreset = (name: (typeof PRESET_NAMES)[number]): void => {
    const twist = SCRIPTED_PRESETS[name];
    setOmega(toText(twist.slice(0, 3)));
    setVelocity(toText(twist.slice(3)));
  };
  return (
    <section aria-label="Screw axis lab"
      className="space-y-2 rounded-lg border border-slate-700/80 bg-slate-950/40 p-3 text-xs leading-relaxed text-slate-400">
      <p className="font-semibold text-slate-200">Screw axis lab (x target, y up, z right)</p>
      <p role="note" className="text-amber-300/90">{SCRIPTED_IDEALISATION_LABEL}</p>
      <ThrowPresets applyPreset={applyPreset} />
      <VectorInput label="Angular velocity (rad/s)" value={omega} onChange={setOmega} />
      <VectorInput label="COM velocity (m/s)" value={velocity} onChange={setVelocity} />
      <TracerRadius factor={factor} onChange={setFactor}
        offsetM={typeof view === "string" || !view.spin ? null : view.com.offsetDM} />
      {typeof view === "string" ? (
        <p role="alert" className="text-rose-300">{view}</p>
      ) : (
        <>
          {view.spin && <SpinDiagram view={view.spin} offsetDM={view.com.offsetDM} />}
          <MotionReadout view={view} />
          {view.spin && <FiniteAxis helical={view.spin.helical} toggle={() => setShowHelical(!showHelical)} />}
        </>
      )}
      <p>
        <a href={AFFINEDRIFT_SCREW_CAVEATS_URL} target="_blank" rel="noreferrer noopener"
          className="text-sky-300 underline decoration-dotted">
          Screw caveats in AffineDrift: what this axis does and does not imply
        </a>
      </p>
    </section>
  );
}
