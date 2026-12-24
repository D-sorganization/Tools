import { useEffect, useMemo, useRef, useState } from "react";

import { APPROVED_VISUAL_CLUB_MESHES, findApprovedVisualMesh } from "../model/planeTiltsLab";
import { solveAutoCenterTilt, traceBallisticFlight, type BallisticTrace } from "../model/planeTiltsAutoCenter";
import {
  DEFAULT_PLANE_TILTS_STATE, encodePlaneTiltsUrlV1, PLANE_TILTS_HASH,
  type PlaneTiltsShareDecodeResult, type PlaneTiltsShareState,
} from "../model/planeTiltsShare";
import { DecimalInput } from "./DecimalInput";

interface Props {
  shared: PlaneTiltsShareDecodeResult | null;
  tilts: { yaw: number; side: number; forward: number };
}

const FIELDS = [
  ["ballSpeedMps", "Ball speed (m/s)"], ["launchAngleRad", "Elevation (rad)"],
  ["azimuthRad", "Azimuth (rad)"], ["spinRadS", "Spin (rad/s)"],
  ["spinAxisTiltRad", "Axis tilt (rad)"],
] as const;
const FIELD = "mt-1 block w-full min-w-0 rounded border border-slate-600 bg-slate-950 p-2 text-slate-100";
const BUTTON = "rounded-md border border-slate-600 px-3 py-2 font-medium hover:bg-slate-800 disabled:opacity-50";
const message = (error: unknown) => error instanceof Error ? error.message : "Flight unavailable";

function preview(state: PlaneTiltsShareState) {
  try {
    const query = encodePlaneTiltsUrlV1(state);
    const url = new URL(window.location.href);
    url.search = query;
    url.hash = PLANE_TILTS_HASH;
    return { href: url.href, trace: traceBallisticFlight(state) };
  } catch (error) {
    return { error: message(error) };
  }
}

function FlightProfile({ trace }: { trace: BallisticTrace }) {
  const { points, endpoint, landed } = trace;
  const lateral = endpoint.yM !== 0 && Math.abs(endpoint.yM) < 0.001
    ? endpoint.yM.toExponential(2) : endpoint.yM.toFixed(3);
  const range = points.map(({ xM }) => xM);
  const left = Math.min(...range);
  const span = Math.max(...range) - left;
  const peak = Math.max(...points.map(({ zM }) => zM));
  const path = points.map(({ xM, zM }) =>
    `${12 + 336 * (xM - left) / (span || 1)},${108 - 94 * zM / (peak || 1)}`).join(" ");
  return (
    <figure className="min-w-0 rounded-lg bg-slate-950 p-3">
      <figcaption className="flex flex-wrap justify-between gap-1 text-xs text-slate-400">
        <span>Height vs. downrange · metres</span><span>Peak sample {peak.toFixed(2)} m</span>
      </figcaption>
      <svg viewBox="0 0 360 120" role="img" aria-label="Flight profile, independently scaled axes"
        className="w-full">
        <path d="M12 14H348 M12 61H348" stroke="#334155" strokeDasharray="3 4" />
        <path d="M12 108H348" stroke="#64748b" />
        <polyline fill="none" stroke="#38bdf8" strokeWidth="2" points={path} />
      </svg>
      <p className="text-sm tabular-nums text-sky-200">
        {landed ? "Landing" : "Time limit reached in flight"} · {endpoint.tS.toFixed(2)} s
      </p>
      <p className="text-xs tabular-nums text-slate-300">
        {endpoint.xM.toFixed(2)} m downrange · {lateral} m lateral
      </p>
    </figure>
  );
}

function ShareActions({ href }: { href: string }) {
  const [notice, setNotice] = useState("");
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(href);
      setNotice("Link copied");
    } catch {
      setNotice("Copy the link address from Open setup.");
    }
  };
  return <>
    <button className={BUTTON} type="button" onClick={copy}>Copy link</button>
    <a href={href} target="_blank" rel="noreferrer" className="text-sky-300 underline">Open setup</a>
    <span role="status">{notice}</span>
  </>;
}

/** Preview independent launch inputs alongside the live double-pendulum orientation. */
export function PlaneTiltsFlight({ shared, tilts }: Props) {
  const panel = useRef<HTMLElement>(null);
  useEffect(() => { if (shared) panel.current?.scrollIntoView?.(); }, [shared]);
  const [launch, setLaunch] = useState(shared?.state ?? DEFAULT_PLANE_TILTS_STATE);
  const [notice, setNotice] = useState(shared?.errorCode ? `Using defaults · ${shared.errorCode}` : "");
  const mesh = findApprovedVisualMesh(launch.clubMeshId);
  const { yaw, side, forward } = tilts;
  const result = useMemo(() => preview({
    ...launch, yawDeg: yaw, sideTiltDeg: side, forwardTiltDeg: forward,
  }), [launch, yaw, side, forward]);
  const change = (update: Partial<PlaneTiltsShareState>) => {
    setNotice("");
    setLaunch({ ...launch, ...update });
  };
  const center = () => {
    try {
      if (result.trace?.landed && result.trace.endpoint.yM === 0) {
        setNotice("Already centered");
        return;
      }
      const solution = solveAutoCenterTilt({ launch, tiltBracketRad: [-Math.PI / 2, Math.PI / 2] });
      change({ spinAxisTiltRad: solution.optimalTiltRad });
    } catch (error) {
      setNotice(message(error));
    }
  };
  return (
    <section ref={panel} aria-label="Plane Tilts flight" id="plane-tilts"
      className="order-first min-w-0 scroll-mt-20 space-y-3 rounded-xl border border-sky-900 bg-slate-900 p-4 text-sm text-slate-300 lg:order-none lg:col-span-2">
      <h2 className="font-semibold text-sky-200">Plane Tilts Lab · Flight preview</h2>
      <p className="text-xs">Enter a launch independently of swing impact. Auto-Center adjusts the spin axis for zero lateral landing offset.</p>
      <div className="grid items-center gap-4 md:grid-cols-2">
        <LaunchFields launch={launch} change={change} />
        {result.trace && <FlightProfile trace={result.trace} />}
      </div>
      <p className="text-xs text-slate-400">Shared setup · yaw {yaw}°, side {side}°, forward {forward}° · launch inputs · {mesh?.clubName} (visual only)</p>
      <div className="flex flex-wrap items-center gap-3 text-xs">
        <button className={BUTTON + " bg-sky-900 text-sky-100"} type="button" disabled={!result.trace}
          onClick={center}>Auto-Center</button>
        {result.href && <ShareActions key={result.href} href={result.href} />}
      </div>
      {(result.error || notice) && <p role="alert" className="text-amber-300">{result.error || notice}</p>}
    </section>
  );
}

function LaunchFields({ launch, change }: {
  launch: PlaneTiltsShareState;
  change: (update: Partial<PlaneTiltsShareState>) => void;
}) {
  return <div className="grid min-w-0 grid-cols-2 gap-3 text-xs">
    {FIELDS.map(([field, label]) => (
      <label key={field}>{label}
        <DecimalInput className={FIELD} value={launch[field]} onCommit={(value) => change({ [field]: value })} />
      </label>
    ))}
    <label>Visual club
      <select className={FIELD} value={launch.clubMeshId} onChange={(event) => {
        const mesh = APPROVED_VISUAL_CLUB_MESHES.find(({ id }) => id === event.target.value);
        if (mesh) change({ clubMeshId: mesh.id });
      }}>
        {APPROVED_VISUAL_CLUB_MESHES.map((mesh) => <option key={mesh.id} value={mesh.id}>{mesh.clubName}</option>)}
      </select>
    </label>
  </div>;
}
