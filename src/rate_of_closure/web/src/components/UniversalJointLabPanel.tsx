import { useMemo, useState } from "react";

import {
  MAX_INPUT_RATE_RAD_S,
  MAX_JOINT_ANGLE_DEG,
  UJ_SOURCE_CITATION,
  computeUniversalJointTransfer,
  evaluatePendulumTriad,
  sweepTransmissionCurve,
} from "../model/universalJointPendulum";

export function UniversalJointLabPanel() {
  const [jointAngleDeg, setJointAngleDeg] = useState(30);
  const [inputRateRadS, setInputRateRadS] = useState(20);
  const [inputPhaseDeg, setInputPhaseDeg] = useState(0);
  const [axialInertiaRatio, setAxialInertiaRatio] = useState(0.1);
  const [gimbalOuterAngleDeg, setGimbalOuterAngleDeg] = useState(30);

  const transfer = useMemo(
    () => computeUniversalJointTransfer({
      jointAngleDeg, inputRateRadS, inputPhaseDeg, inputTorqueNm: 10,
    }),
    [jointAngleDeg, inputRateRadS, inputPhaseDeg],
  );
  const triad = useMemo(
    () => evaluatePendulumTriad({
      outerAngleDeg: gimbalOuterAngleDeg, innerAngleDeg: 28,
      outerRateRadS: inputRateRadS, innerRateRadS: inputRateRadS * 0.5, axialInertiaRatio,
    }),
    [gimbalOuterAngleDeg, inputRateRadS, axialInertiaRatio],
  );
  const curve = useMemo(
    () => sweepTransmissionCurve(jointAngleDeg, inputRateRadS, 36),
    [jointAngleDeg, inputRateRadS],
  );
  const maxRatio = useMemo(
    () => Math.max(1.5, ...curve.map((pt) => Math.max(pt.speedRatio, pt.idealTorqueRatio))),
    [curve],
  );
  const toPts = (pick: (pt: (typeof curve)[number]) => number) => curve
    .map((pt) => `${(24 + (pt.phaseDeg / 360) * 292).toFixed(1)},${(95 - (pick(pt) / maxRatio) * 80).toFixed(1)}`)
    .join(" ");

  return (
    <section aria-label="Universal-Joint Pendulum Lab"
      className="space-y-3 rounded-xl border border-slate-800/80 bg-slate-900/60 p-4 text-xs">
      <div className="flex items-baseline justify-between gap-2">
        <h3 className="text-sm font-semibold text-sky-200">Universal-Joint Pendulum Lab (Offline)</h3>
        <span className="text-[11px] text-slate-400">Muse port · {UJ_SOURCE_CITATION.trackingRef}</span>
      </div>

      <div className="grid gap-3 sm:grid-cols-2">
        <label className="flex flex-col gap-1 text-slate-300">
          <span>Joint bend angle (deg): {jointAngleDeg}°</span>
          <input type="range" aria-label="Joint bend angle (deg)" min={0} max={MAX_JOINT_ANGLE_DEG}
            step={1} value={jointAngleDeg} onChange={(e) => setJointAngleDeg(Number(e.target.value))} />
        </label>
        <label className="flex flex-col gap-1 text-slate-300">
          <span>Input angular rate (rad/s): {inputRateRadS}</span>
          <input type="range" aria-label="Input angular rate (rad/s)" min={0} max={MAX_INPUT_RATE_RAD_S}
            step={1} value={inputRateRadS} onChange={(e) => setInputRateRadS(Number(e.target.value))} />
        </label>
        <label className="flex flex-col gap-1 text-slate-300">
          <span>Input shaft phase θ (deg): {inputPhaseDeg}°</span>
          <input type="range" aria-label="Input shaft phase θ (deg)" min={0} max={360}
            step={5} value={inputPhaseDeg} onChange={(e) => setInputPhaseDeg(Number(e.target.value))} />
        </label>
        <label className="flex flex-col gap-1 text-slate-300">
          <span>Axial inertia I₃/I₁: {axialInertiaRatio.toFixed(2)}</span>
          <input type="range" aria-label="Axial inertia ratio" min={0} max={1}
            step={0.05} value={axialInertiaRatio} onChange={(e) => setAxialInertiaRatio(Number(e.target.value))} />
        </label>
        <label className="flex flex-col gap-1 text-slate-300">
          <span>Gimbal outer angle φ (deg): {gimbalOuterAngleDeg}°</span>
          <input type="range" aria-label="Gimbal outer angle φ (deg)" min={-85} max={85}
            step={1} value={gimbalOuterAngleDeg}
            onChange={(e) => setGimbalOuterAngleDeg(Number(e.target.value))} />
        </label>
      </div>

      <dl className="grid grid-cols-2 gap-2 rounded-lg bg-slate-950/70 p-2.5 sm:grid-cols-4">
        <div><dt className="text-slate-400">Speed ratio ω_out/ω_in</dt>
          <dd className="font-mono text-sky-300">{transfer.speedRatio.toFixed(4)}</dd></div>
        <div><dt className="text-slate-400">Output rate ω_out</dt>
          <dd className="font-mono text-slate-100">{transfer.outputRateRadS.toFixed(2)} rad/s</dd></div>
        <div><dt className="text-slate-400">Ideal torque ratio</dt>
          <dd className="font-mono text-teal-300">{transfer.idealTorqueRatio.toFixed(4)}</dd></div>
        <div><dt className="text-slate-400">Output torque τ_out</dt>
          <dd className="font-mono text-slate-100">{transfer.outputTorqueNm.toFixed(2)} N·m</dd></div>
        <div><dt className="text-slate-400">Axial spin ω₃</dt>
          <dd className="font-mono text-slate-200">{triad.axialSpinRadS.toFixed(3)} rad/s</dd></div>
        <div><dt className="text-slate-400">Constraint torque λ/I₁</dt>
          <dd aria-label="Constraint torque λ / I₁" className="font-mono text-emerald-300">{triad.constraintTorqueNorm.toFixed(3)} s⁻²</dd></div>
        <div><dt className="text-slate-400">dL_Z/dt / I₁ (λ cos φ, gimbal φ)</dt>
          <dd aria-label="Vertical constraint torque λ cos φ / I₁" className="font-mono text-slate-200">{triad.verticalMomentumRateNorm.toFixed(3)} s⁻²</dd></div>
      </dl>

      <svg viewBox="0 0 330 105" role="img" aria-label="Cardan speed ratio and torque ratio vs phase"
        className="h-28 w-full rounded bg-slate-950/90">
        <line x1="24" y1="95" x2="316" y2="95" stroke="#475569" strokeWidth="1" />
        <polyline fill="none" stroke="#38bdf8" strokeWidth="2" points={toPts((p) => p.speedRatio)} />
        <polyline fill="none" stroke="#2dd4bf" strokeWidth="1.5" strokeDasharray="4 2"
          points={toPts((p) => p.idealTorqueRatio)} />
        <text x="26" y="14" fill="#38bdf8" fontSize="9">ω_out/ω_in (solid) · τ_out/τ_in (dashed)</text>
      </svg>

      <p className="text-[11px] text-slate-400">
        Ideal Cardan coupling is lossless (τ_out·ω_out = τ_in·ω_in). λ is the
        blocked-axis constraint torque of a separate gimbal triad, from the
        torque-free reduced equations (gravity off, gimbal outer angle φ from
        its own slider, inner angle ψ = 28°, φ′ = ω_in, ψ′ = ω_in/2); it does no
        work. The Cardan bend angle δ and input shaft phase θ do not drive it.
      </p>

      <p className="text-[11px] text-slate-400">
        Source:{" "}
        <a href={UJ_SOURCE_CITATION.articleUrl} target="_blank" rel="noreferrer"
          className="text-sky-400 underline-offset-2 hover:underline">
          AffineDrift — {UJ_SOURCE_CITATION.title}
        </a>{" "}
        (<code>{UJ_SOURCE_CITATION.articlePath}</code>).
      </p>
    </section>
  );
}
