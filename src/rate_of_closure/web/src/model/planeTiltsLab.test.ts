import { describe, expect, it } from "vitest";

import type { Vec3 } from "./impactPhysics";
import {
  APPROVED_VISUAL_CLUB_MESHES,
  buildPathTraces,
  buildPlaneAxisGuide,
  findApprovedVisualMesh,
  isExcludedOrHiddenClubMesh,
  visualOnlyMeshLabel,
} from "./planeTiltsLab";

const sample = (t: number, head: Vec3, joints: Vec3[]) => ({
  t, position: head, joints,
});

describe("buildPathTraces", () => {
  it("separates hand (penultimate joint) and clubhead paths up to a time", () => {
    const traces = buildPathTraces([
      sample(0, [0, 0, 0], [[0, 1, 0], [1, 1, 0], [0, 0, 0]]),
      sample(0.5, [2, 0, 0], [[0, 1, 0], [1, 2, 0], [2, 0, 0]]),
      sample(1, [3, 0, 0], [[0, 1, 0], [1, 3, 0], [3, 0, 0]]),
    ], 0.5);
    expect(traces.clubheadPathM).toEqual([[0, 0, 0], [2, 0, 0]]);
    expect(traces.handPathM).toEqual([[1, 1, 0], [1, 2, 0]]);
    expect(traces.clubheadSampleCount).toBe(2);
    expect(traces.handSampleCount).toBe(2);
  });

  it("returns an empty hand path for manual samples without joints", () => {
    const traces = buildPathTraces([sample(0, [0, 0, 0], [])]);
    expect(traces.handPathM).toEqual([]);
    expect(traces.clubheadPathM).toEqual([[0, 0, 0]]);
  });

  it("rejects empty samples, non-finite times and non-finite points", () => {
    expect(() => buildPathTraces([])).toThrow(RangeError);
    expect(() => buildPathTraces([sample(0, [0, 0, 0], [])], Number.NaN)).toThrow(RangeError);
    expect(() => buildPathTraces([sample(0, [Number.NaN, 0, 0], [])])).toThrow(RangeError);
  });
});

describe("buildPlaneAxisGuide", () => {
  it("is the identity frame at zero tilt", () => {
    const guide = buildPlaneAxisGuide({ yawDeg: 0, sideTiltDeg: 0, forwardTiltDeg: 0 }, [1, 2, 3], 2);
    expect(guide.axes.map((a) => a.direction)).toEqual([[1, 0, 0], [0, 1, 0], [0, 0, 1]]);
    expect(guide.axes[1].tip).toEqual([1, 4, 3]);
  });

  it("keeps an orthonormal frame under combined tilts and yaw rotates target", () => {
    const guide = buildPlaneAxisGuide({ yawDeg: 90, sideTiltDeg: 20, forwardTiltDeg: -10 });
    const dirs = guide.axes.map((a) => a.direction);
    for (const d of dirs) expect(Math.hypot(...d)).toBeCloseTo(1, 9);
    // Pure yaw about up keeps the up axis vertical.
    const yawOnly = buildPlaneAxisGuide({ yawDeg: 90, sideTiltDeg: 0, forwardTiltDeg: 0 });
    expect(yawOnly.axes[1].direction[1]).toBeCloseTo(1, 9);
    expect(yawOnly.axes[0].direction[1]).toBeCloseTo(0, 9);
    const dot = (a: Vec3, b: Vec3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    expect(dot(dirs[0], dirs[1])).toBeCloseTo(0, 9);
    expect(dot(dirs[0], dirs[2])).toBeCloseTo(0, 9);
  });

  it("rejects non-finite tilts and non-positive length", () => {
    expect(() => buildPlaneAxisGuide({ yawDeg: Number.NaN, sideTiltDeg: 0, forwardTiltDeg: 0 })).toThrow(RangeError);
    expect(() => buildPlaneAxisGuide({ yawDeg: 0, sideTiltDeg: 0, forwardTiltDeg: 0 }, [0, 0, 0], 0)).toThrow(RangeError);
  });
});

describe("approved visual-only club meshes", () => {
  it("approves only Driver 10.5 gs3dx and 7-iron, labelled visual-only", () => {
    expect(APPROVED_VISUAL_CLUB_MESHES.map((m) => m.id)).toEqual(["driver-10.5", "iron-7"]);
    for (const mesh of APPROVED_VISUAL_CLUB_MESHES) {
      expect(mesh.visualOnly).toBe(true);
      expect(visualOnlyMeshLabel(mesh)).toContain("Visual-only");
      expect(visualOnlyMeshLabel(mesh)).toContain("does not drive inertia");
    }
    expect(findApprovedVisualMesh("gs3dx_driver_head.stl")?.id).toBe("driver-10.5");
    expect(findApprovedVisualMesh("Driver 10.5°")?.id).toBe("driver-10.5");
    expect(findApprovedVisualMesh("7-Iron")?.id).toBe("iron-7");
  });

  it("excludes the held 460cc XML and hides staged v2/v3 candidates", () => {
    expect(isExcludedOrHiddenClubMesh("driver-head-460cc.xml")).toBe(true);
    expect(isExcludedOrHiddenClubMesh("driver_460cc_v2.stl")).toBe(true);
    expect(isExcludedOrHiddenClubMesh("driver_460cc_v3.xml")).toBe(true);
    expect(findApprovedVisualMesh("driver-head-460cc.xml")).toBeUndefined();
    expect(findApprovedVisualMesh("driver_460cc_v2.stl")).toBeUndefined();
    expect(isExcludedOrHiddenClubMesh("gs3dx_driver_head.stl")).toBe(false);
  });
});
