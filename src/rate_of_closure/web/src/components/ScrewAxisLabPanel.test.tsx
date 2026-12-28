import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { ScrewAxisLabPanel } from "./ScrewAxisLabPanel";
import { FOOTBALL_LEAD_MPER_TURN } from "../model/screwAxisExplainer";

const readout = () => screen.getByRole("list", { name: "Screw axis readout" });
const RULER = '[aria-label="Offset ruler from the COM to the axis"]';

describe("ScrewAxisLabPanel", () => {
  it("shows the football throw with pitch and lead as separate quantities", () => {
    render(<ScrewAxisLabPanel />);
    expect(readout()).toHaveTextContent("State: screw");
    expect(readout()).toHaveTextContent("Instantaneous screw axis (from the velocity at the COM): [0.000, 0.000, 1.000]");
    expect(readout()).toHaveTextContent("Offset from the COM to the axis: 0.0443 m perpendicular");
    expect(readout()).toHaveTextContent("an offset, not the axis location");
    expect(readout()).toHaveTextContent("Pitch h: 0.3154 m/rad");
    expect(readout()).toHaveTextContent(`Lead 2*pi*h: ${FOOTBALL_LEAD_MPER_TURN.toFixed(4)} m/turn`);
    expect(readout()).toHaveTextContent("a different quantity from pitch");
  });

  it("keeps pitch and lead apart for a twist whose values differ", () => {
    render(<ScrewAxisLabPanel />);
    fireEvent.change(screen.getByLabelText("Angular velocity (rad/s) z"), { target: { value: "2" } });
    fireEvent.change(screen.getByLabelText("COM velocity (m/s) z"), { target: { value: "1" } });
    expect(readout()).toHaveTextContent("Pitch h: 0.5000 m/rad");
    expect(readout()).toHaveTextContent("Lead 2*pi*h: 3.1416 m/turn");
  });

  it("presents the tracer as a modelled illustration, not a real path", () => {
    render(<ScrewAxisLabPanel />);
    expect(readout()).toHaveTextContent("modelled rolling-cylinder illustration");
    expect(readout()).not.toHaveTextContent("the real path");
  });

  it.each([
    ["0.5", "Tracer at 0.0221 m: curtate (r/d = 0.500)"],
    ["1", "Tracer at 0.0443 m: cycloid (r/d = 1.000)"],
    ["1.5", "Tracer at 0.0664 m: prolate (r/d = 1.500)"],
  ])("names the trochoid the %sd tracer draws", (factor, text) => {
    render(<ScrewAxisLabPanel />);
    fireEvent.change(screen.getByLabelText("Tracer radius"), { target: { value: factor } });
    expect(readout()).toHaveTextContent(text);
  });

  it("gives no radius ratio once the axis does not translate", () => {
    render(<ScrewAxisLabPanel />);
    fireEvent.change(screen.getByLabelText("COM velocity (m/s) x"), { target: { value: "0" } });
    expect(readout()).toHaveTextContent("Tracer at 0.0443 m: helix");
    expect(readout()).not.toHaveTextContent("r/d");
  });

  it.each([
    ["0.5", "0.02215 m", "curtate"],
    ["1", "0.0443 m", "cycloid"],
    ["1.5", "0.06645 m", "prolate"],
  ])("shows the physical radius for factor %s when d is zero and restores the ratio", (factor, radius, curve) => {
    render(<ScrewAxisLabPanel />);
    const control = screen.getByLabelText("Tracer radius");
    fireEvent.change(control, { target: { value: factor } });
    fireEvent.change(screen.getByLabelText("COM velocity (m/s) x"), { target: { value: "0" } });
    expect(control).toHaveDisplayValue(radius);
    expect(control).toHaveAccessibleDescription(/axis passes through the COM/);
    expect(readout()).toHaveTextContent(`Tracer at ${radius}: helix`);
    expect(readout()).not.toHaveTextContent("r/d");
    fireEvent.click(screen.getByRole("button", { name: "frisbee" }));
    expect(control).toHaveDisplayValue(`${factor}d`);
    expect(control).toHaveAccessibleDescription(/multiple of the offset/);
    expect(readout()).toHaveTextContent(curve);
  });

  it("labels the input as a scripted idealisation", () => {
    render(<ScrewAxisLabPanel />);
    expect(screen.getByRole("note")).toHaveTextContent("Scripted constant-twist idealisation");
    expect(screen.getByRole("note")).toHaveTextContent("not a measurement");
  });

  it("draws the tracer before offering the frozen-screw helix", () => {
    const { container } = render(<ScrewAxisLabPanel />);
    expect(screen.getByLabelText("Tracer path")).toBeInTheDocument();
    expect(container.querySelector('[aria-label="Frozen-screw helix"]')).toBeNull();
    fireEvent.click(screen.getByRole("checkbox", { name: /frozen-screw helix/ }));
    expect(container.querySelector('[aria-label="Frozen-screw helix"]')).not.toBeNull();
  });

  it("labels the optional amber path with the moving-ISA viewport caption", () => {
    render(<ScrewAxisLabPanel />);
    const caption = "Path this point would follow if the current screw stayed fixed";
    expect(screen.getByText(caption)).toBeVisible();
    expect(screen.getByRole("checkbox", { name: /Show frozen-screw helix/ }))
      .toHaveAccessibleDescription(caption);
  });

  it.each(["pure translation", "at rest"])("omits axis geometry and controls for %s", (state) => {
    render(<ScrewAxisLabPanel />);
    fireEvent.click(screen.getByRole("checkbox", { name: /frozen-screw helix/ }));
    fireEvent.click(screen.getByRole("button", { name: /finite helical axis/ }));
    const spin = screen.getByLabelText("Angular velocity (rad/s) z");
    fireEvent.change(spin, { target: { value: "0" } });
    if (state === "at rest") {
      for (const axis of ["x", "z"]) {
        fireEvent.change(screen.getByLabelText(`COM velocity (m/s) ${axis}`), { target: { value: "0" } });
      }
    }
    expect(readout()).toHaveTextContent(`State: ${state}`);
    expect(readout()).not.toHaveTextContent(/Instantaneous screw axis|Offset from the COM/);
    expect(readout()).toHaveTextContent(state === "at rest" ? "stationary" : "straight line");
    expect(screen.queryByLabelText("Instantaneous axis")).toBeNull();
    expect(screen.queryByLabelText("Tracer path viewed along the spin axis")).toBeNull();
    expect(screen.queryByLabelText("Finite helical axis readout")).toBeNull();
    expect(screen.queryByRole("checkbox", { name: /frozen-screw helix/ })).toBeNull();
    expect(screen.queryByRole("button", { name: /finite helical axis/ })).toBeNull();
    expect(screen.getByLabelText("Tracer radius")).toBeDisabled();
    fireEvent.change(spin, { target: { value: "1" } });
    expect(screen.getByLabelText("Instantaneous axis")).toBeInTheDocument();
    expect(screen.getByLabelText("Tracer radius")).toBeEnabled();
  });

  it("shows the finite helical axis only on demand", () => {
    render(<ScrewAxisLabPanel />);
    expect(screen.queryByRole("list", { name: "Finite helical axis readout" })).toBeNull();
    fireEvent.click(screen.getByRole("button", { name: /finite helical axis/ }));
    const fha = screen.getByRole("list", { name: "Finite helical axis readout" });
    expect(fha).toHaveTextContent("Finite axis point closest to the COM at the interval start: [0.035, 0.035, 0.000] m");
    expect(fha).toHaveTextContent("Rotation over the interval: 1.5708 rad");
    expect(fha).toHaveTextContent("advance along the axis 0.4954 m");
  });

  it("names each singular state instead of one generic warning", () => {
    render(<ScrewAxisLabPanel />);
    fireEvent.change(screen.getByLabelText("Angular velocity (rad/s) z"), { target: { value: "0" } });
    expect(readout()).toHaveTextContent("State: pure translation");
    expect(readout()).toHaveTextContent("the axis is at infinity");
    expect(readout()).toHaveTextContent("Pitch h: undefined (no spin)");
    fireEvent.change(screen.getByLabelText("COM velocity (m/s) x"), { target: { value: "0" } });
    fireEvent.change(screen.getByLabelText("COM velocity (m/s) z"), { target: { value: "0" } });
    expect(readout()).toHaveTextContent("State: at rest");
    expect(readout()).toHaveTextContent("there is no axis");
  });

  it("shows the scale-aware thresholds and links the AffineDrift caveat", () => {
    render(<ScrewAxisLabPanel />);
    expect(readout()).toHaveTextContent(/Scale-aware thresholds at 0\.3154 m/);
    const caveat = screen.getByRole("link", { name: /Screw caveats in AffineDrift/ });
    expect(caveat).toHaveAttribute("href", expect.stringContaining("github.com/D-sorganization/AffineDrift"));
  });

  it("surfaces invalid input as an alert instead of a NaN readout", () => {
    render(<ScrewAxisLabPanel />);
    fireEvent.change(screen.getByLabelText("COM velocity (m/s) x"), { target: { value: "" } });
    expect(screen.getByRole("alert")).toHaveTextContent(/finite/);
    fireEvent.change(screen.getByLabelText("COM velocity (m/s) x"), { target: { value: "1" } });
    fireEvent.change(screen.getByLabelText("Angular velocity (rad/s) x"), { target: { value: "1e400" } });
    expect(screen.getByRole("alert")).toHaveTextContent(/finite/);
  });

  it("switches the scripted preset between the football and frisbee throws", () => {
    render(<ScrewAxisLabPanel />);
    fireEvent.click(screen.getByRole("button", { name: /frisbee/i }));
    expect(readout()).toHaveTextContent("Offset from the COM to the axis: 0.2018 m");
    expect(readout()).toHaveTextContent("Pitch h: 0.0177 m/rad");
    expect(readout()).toHaveTextContent("Lead 2*pi*h: 0.1109 m/turn");
    fireEvent.click(screen.getByRole("button", { name: /football/i }));
    expect(readout()).toHaveTextContent("Offset from the COM to the axis: 0.0443 m");
    expect(readout()).toHaveTextContent("Pitch h: 0.3154 m/rad");
  });

  it("gives every labelled SVG graphic a role that can carry its name", () => {
    const { container } = render(<ScrewAxisLabPanel />);
    fireEvent.click(screen.getByRole("checkbox", { name: /frozen-screw helix/ }));
    const labelled = [...container.querySelectorAll("svg [aria-label]")];
    expect(labelled.length).toBeGreaterThan(0);
    for (const node of labelled) {
      const name = node.getAttribute("aria-label") ?? "unlabelled graphic";
      expect(node.getAttribute("role"), `${name} needs a role before aria-label is allowed`).not.toBeNull();
    }
  });

  it("draws the COM-to-axis offset ruler labelled in metres", () => {
    const { container } = render(<ScrewAxisLabPanel />);
    const ruler = container.querySelector(RULER);
    expect(ruler).not.toBeNull();
    expect(ruler?.querySelector("line")).not.toBeNull();
    expect(ruler?.textContent).toContain("0.0443");
  });

  it("drops the offset ruler once there is no axis to be offset from", () => {
    const { container } = render(<ScrewAxisLabPanel />);
    fireEvent.change(screen.getByLabelText("Angular velocity (rad/s) z"), { target: { value: "0" } });
    expect(readout()).toHaveTextContent("State: pure translation");
    expect(container.querySelector(RULER)).toBeNull();
  });

  it("drops the offset ruler for a screw whose axis runs through the COM", () => {
    const { container } = render(<ScrewAxisLabPanel />);
    fireEvent.change(screen.getByLabelText("COM velocity (m/s) x"), { target: { value: "0" } });
    expect(readout()).toHaveTextContent("State: screw");
    expect(readout()).toHaveTextContent("Offset from the COM to the axis: 0.0000 m");
    expect(container.querySelector(RULER)).toBeNull();
  });
});
