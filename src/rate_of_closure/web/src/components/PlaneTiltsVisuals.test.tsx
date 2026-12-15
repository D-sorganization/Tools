import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { PlaneTiltsVisuals } from "./PlaneTiltsVisuals";

describe("PlaneTiltsVisuals", () => {
  it("renders the axis guide, traces legend and visual-only mesh label without hidden meshes", () => {
    render(
      <PlaneTiltsVisuals
        tilts={{ yawDeg: 10, sideTiltDeg: -45, forwardTiltDeg: 0 }}
        handSampleCount={3}
        clubheadSampleCount={3}
        clubName="Driver 10.5°"
      />,
    );
    expect(screen.getByText(/Plane axis guide/i)).toBeInTheDocument();
    expect(screen.getByText(/Hand path/i)).toBeInTheDocument();
    expect(screen.getByText(/Clubhead path/i)).toBeInTheDocument();
    expect(screen.getByText(/Visual-only mesh/i)).toBeInTheDocument();
    expect(screen.getByText(/gs3dx_driver_head\.stl/)).toBeInTheDocument();
    expect(screen.queryByText(/460cc/)).not.toBeInTheDocument();
    expect(screen.queryByText(/driver_460cc_v[23]/i)).not.toBeInTheDocument();
  });
});
