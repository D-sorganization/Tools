import {
  buildPlaneAxisGuide,
  findApprovedVisualMesh,
  visualOnlyMeshLabel,
  type PlaneTiltsDeg,
} from "../model/planeTiltsLab";

interface Props {
  tilts: PlaneTiltsDeg;
  handSampleCount: number;
  clubheadSampleCount: number;
  /** Selected club name (e.g. "Driver 10.5°"); only approved meshes are labelled. */
  clubName?: string | null;
}

const format = (value: number): string => value.toFixed(2);

/** Axis-guide readout, trace legend and visual-only mesh label for the lab. */
export function PlaneTiltsVisuals({ tilts, handSampleCount, clubheadSampleCount, clubName }: Props) {
  const guide = buildPlaneAxisGuide(tilts);
  const mesh = clubName ? findApprovedVisualMesh(clubName) : undefined;
  return (
    <div className="space-y-1 rounded-lg border border-slate-700/80 bg-slate-950/40 p-3 text-xs leading-relaxed text-slate-400">
      <p aria-label="Plane axis guide" className="font-semibold text-slate-200">
        Plane axis guide (3D)
      </p>
      <ul aria-label="Plane axis directions" className="space-y-0.5">
        {guide.axes.map((axis) => (
          <li key={axis.name}>
            {axis.name}: [{axis.direction.map(format).join(", ")}]
          </li>
        ))}
      </ul>
      <p>
        <span className="text-amber-300">Hand path</span>
        {" "}({handSampleCount} samples) ·{" "}
        <span className="text-sky-300">Clubhead path</span>
        {" "}({clubheadSampleCount} samples)
      </p>
      {mesh && (
        <p role="status">
          {mesh.clubName}: {visualOnlyMeshLabel(mesh)}
        </p>
      )}
    </div>
  );
}
