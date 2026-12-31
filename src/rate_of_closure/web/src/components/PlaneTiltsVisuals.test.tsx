import { cleanup, fireEvent, render, renderHook, screen, within } from "@testing-library/react";
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";

import { useAppWorkspace } from "../hooks/useAppWorkspace";
import { DEFAULT_PRIMARY_VIEW_STATE, PRIMARY_VIEW_STORAGE_KEY } from "../model/viewPreferences";
import { traceBallisticFlight } from "../model/planeTiltsAutoCenter";
import { runSimulation } from "../model/simulation";
import { decodePlaneTiltsUrlV1, encodePlaneTiltsUrlV1, DEFAULT_PLANE_TILTS_STATE } from "../model/planeTiltsShare";
import { installSimulationPanelTestEnvironment, renderSimulationPanel } from "./simulationPanelTestSupport";
import * as scene from "./swingSceneDraw";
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

describe("Plane Tilts flight links", () => {
  const example = {
    ...DEFAULT_PLANE_TILTS_STATE, yawDeg: 11, sideTiltDeg: -32.5, forwardTiltDeg: 4,
    azimuthRad: 0.05, spinRadS: 245.25, clubMeshId: "iron-7" as const,
  };
  const query = encodePlaneTiltsUrlV1(example);
  const open = (search = query) => {
    history.replaceState(null, "", `/tools/lab/?${search}#plane-tilts`);
    renderSimulationPanel();
    return within(screen.getByRole("region", { name: "Plane Tilts flight" }));
  };
  beforeAll(installSimulationPanelTestEnvironment);
  afterEach(() => {
    cleanup();
    history.replaceState(null, "", "/");
    localStorage.clear();
    Reflect.deleteProperty(navigator, "clipboard");
  });

  it.each([
    [0, 0, 30], [0, 0, -30], [35, -45, 18], [-70, 22, -12],
  ])("aligns the canvas and readout with swing yaw %i, side %i, forward %i",
    (yawDeg, sideTiltDeg, forwardTiltDeg) => {
      const draw = vi.spyOn(scene, "drawSwingScene");
      try {
        const setup = encodePlaneTiltsUrlV1({ ...example, yawDeg, sideTiltDeg, forwardTiltDeg });
        const panel = open(setup);
        const [, run, options] = draw.mock.calls[draw.mock.calls.length - 1];
        const [pivot, hand] = run!.swing[0].joints;
        // The initial shoulder is at -pi/2. The arm points along negative target.
        const arm = pivot.map((value, index) => value - hand[index]);
        const length = Math.hypot(...arm);
        const target = arm.map((value) => value / length);
        const guide = options.planeAxisGuide!;
        expect(guide.axes[0].name).toBe("target");
        target.forEach((value, index) => {
          expect(guide.axes[0].direction[index]).toBeCloseTo(value, 12);
        });
        const readout = screen.getByLabelText("Plane axis directions");
        for (const { name, direction } of guide.axes) {
          expect(readout).toHaveTextContent(`${name}: [${direction.map(v => v.toFixed(2)).join(", ")}]`);
        }
        const link = panel.getByRole<HTMLAnchorElement>("link", { name: "Open setup" });
        expect(new URL(link.href).search).toBe(`?${setup}`);
      } finally {
        draw.mockRestore();
      }
    });

  it("keeps the guide with the last successful swing through edits and failed runs", () => {
    const execute = vi.fn(runSimulation);
    const draw = vi.spyOn(scene, "drawSwingScene");
    try {
      history.replaceState(null, "", `/?${query}#plane-tilts`);
      renderSimulationPanel(null, undefined, execute);
      const axes = screen.getByLabelText("Plane axis directions");
      const readout = axes.textContent;
      const accepted = draw.mock.lastCall!;
      const edit = screen.getByLabelText("Plane Forward Tilt deg");
      fireEvent.change(edit, { target: { value: "30" } });
      fireEvent.blur(edit);
      const link = screen.getByRole<HTMLAnchorElement>("link", { name: "Open setup" });
      expect(decodePlaneTiltsUrlV1(link.href).state.forwardTiltDeg).toBe(30);
      expect.soft(axes.textContent).toBe(readout);
      execute.mockImplementationOnce(() => { throw new Error("test rejection"); });
      const run = screen.getByRole("button", { name: "Run Simulation" });
      fireEvent.click(run);
      expect(screen.getByText(/prior accepted scene retained/)).toBeInTheDocument();
      const retained = draw.mock.lastCall!;
      expect(retained[1]).toBe(accepted[1]);
      expect.soft(retained[2].planeAxisGuide).toEqual(accepted[2].planeAxisGuide);
      expect.soft(axes.textContent).toBe(readout);
      fireEvent.click(run);
      expect(draw.mock.lastCall![1]).not.toBe(accepted[1]);
      expect(axes.textContent).not.toBe(readout);
    } finally {
      draw.mockRestore();
    }
  });

  it("opens Simulation for a shared setup and leaves unrelated queries alone", () => {
    history.replaceState(null, "", "/?v=1");
    expect(renderHook(useAppWorkspace).result.current.viewState.active).toBe("explorer");
    history.replaceState(null, "", `/?${query}#plane-tilts`);
    expect(renderHook(useAppWorkspace).result.current.viewState.active).toBe("simulation");
  });

  it("reveals a hidden Simulation tab without overwriting saved navigation on arrival", () => {
    const saved = JSON.stringify({ ...DEFAULT_PRIMARY_VIEW_STATE, visible: ["explorer"] });
    localStorage.setItem(PRIMARY_VIEW_STORAGE_KEY, saved);
    history.replaceState(null, "", `/?${query}#plane-tilts`);
    const { result } = renderHook(useAppWorkspace);
    expect(result.current.viewState.visible).toContain("simulation");
    expect(localStorage.getItem(PRIMARY_VIEW_STORAGE_KEY)).toBe(saved);
  });

  it("restores every field and shares the current orientation and solved tilt at full precision", async () => {
    const panel = open();
    expect(screen.getByLabelText("Swing Source")).toHaveValue("double_pendulum");
    expect(screen.getByLabelText("Plane Side Tilt deg")).toHaveValue("-32.5");
    expect(panel.getByLabelText("Visual club")).toHaveValue("iron-7");
    const link = () => panel.getByRole<HTMLAnchorElement>("link", { name: "Open setup" }).href;
    expect(new URL(link()).search).toBe(`?${query}`);
    expect(panel.getByRole("img", { name: /Flight profile/ })).toBeInTheDocument();
    const yaw = screen.getByLabelText("Plane Yaw deg");
    fireEvent.change(yaw, { target: { value: "-14.25" } });
    fireEvent.blur(yaw);
    fireEvent.click(panel.getByRole("button", { name: "Auto-Center" }));
    const saved = decodePlaneTiltsUrlV1(link()).state;
    expect(saved).toEqual({ ...example, yawDeg: -14.25, spinAxisTiltRad: expect.any(Number) });
    const trace = traceBallisticFlight(saved);
    expect(trace.landed).toBe(true);
    expect(Math.abs(trace.endpoint.yM)).toBeLessThanOrEqual(1e-6);
    expect(panel.getByRole("figure")).not.toHaveTextContent("-0.000 m lateral");
    expect(new URL(link()).pathname).toBe("/tools/lab/");
    const writeText = vi.fn().mockResolvedValue(undefined);
    Object.defineProperty(navigator, "clipboard", { configurable: true, value: { writeText } });
    fireEvent.click(panel.getByRole("button", { name: "Copy link" }));
    expect(await panel.findByText("Link copied")).toBeInTheDocument();
    expect(writeText).toHaveBeenCalledWith(link());
  });

  it("reports corrupt links and blocks invalid edits without retaining stale output", () => {
    const panel = open(query + "&yaw=9");
    expect(panel.getByRole("alert")).toHaveTextContent("SHARE_DUPLICATE_FIELD");
    expect(screen.getByLabelText("Plane Side Tilt deg")).toHaveValue("0");
    const speed = panel.getByLabelText("Ball speed (m/s)");
    fireEvent.change(speed, { target: { value: "0" } });
    fireEvent.blur(speed);
    expect(panel.queryByRole("link")).toBeNull();
    expect(panel.queryByRole("img")).toBeNull();
    expect(panel.getByText("Auto-Center")).toBeDisabled();
  });

  it("reveals the shared panel, labels its visual asset and preserves a centered spinless launch", () => {
    const scroll = vi.fn();
    Object.defineProperty(HTMLElement.prototype, "scrollIntoView", { configurable: true, value: scroll });
    try {
      const panel = open(encodePlaneTiltsUrlV1({ ...example, spinRadS: 0, azimuthRad: 0 }));
      expect(scroll.mock.contexts).toContain(screen.getByRole("region", { name: "Plane Tilts flight" }));
      expect(panel.getByText(/7-Iron.*visual/i)).toBeInTheDocument();
      fireEvent.click(panel.getByText("Auto-Center"));
      expect(panel.getByLabelText("Axis tilt (rad)")).toHaveValue("0");
    } finally {
      Reflect.deleteProperty(HTMLElement.prototype, "scrollIntoView");
    }
  });

  it("distinguishes a time-limited trace from a landing", () => {
    const panel = open(encodePlaneTiltsUrlV1({ ...example, ballSpeedMps: 150, launchAngleRad: 1.2 }));
    expect(panel.getByRole("figure")).toHaveTextContent("Time limit reached in flight");
    expect(panel.getByRole("figure")).not.toHaveTextContent("Landing");
  });

  it("keeps the launch intact when the solver cannot bracket the target", () => {
    const panel = open(encodePlaneTiltsUrlV1({ ...example, spinRadS: 0, spinAxisTiltRad: 0.14 }));
    fireEvent.click(panel.getByText("Auto-Center"));
    expect(panel.getByRole("alert")).toHaveTextContent("AUTO_CENTER_UNBRACKETED");
    expect(panel.getByLabelText("Axis tilt (rad)")).toHaveValue("0.14");
  });
});
