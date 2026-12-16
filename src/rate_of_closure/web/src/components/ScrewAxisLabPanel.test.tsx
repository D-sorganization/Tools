import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { ScrewAxisLabPanel } from "./ScrewAxisLabPanel";

describe("ScrewAxisLabPanel", () => {
  it("shows the finite screw for the default twist", () => {
    render(<ScrewAxisLabPanel />);
    const readout = screen.getByRole("list", { name: "Screw axis readout" });
    expect(readout).toHaveTextContent("Motion: finite");
    expect(readout).toHaveTextContent("Axis direction: [0.000, 1.000, 0.000]");
    expect(readout).toHaveTextContent("Pitch: 0.125 m/rad");
    expect(readout).toHaveTextContent("right-handed helix");
  });

  it("reports translation without inventing an axis", () => {
    render(<ScrewAxisLabPanel />);
    fireEvent.change(screen.getByLabelText("Angular velocity (rad/s) y"), { target: { value: "0" } });
    const readout = screen.getByRole("list", { name: "Screw axis readout" });
    expect(readout).toHaveTextContent("Motion: translation");
    expect(readout).toHaveTextContent("Axis point: none");
    expect(readout).toHaveTextContent("no finite axis to draw");
  });

  it("surfaces invalid input as an alert instead of a NaN readout", () => {
    render(<ScrewAxisLabPanel />);
    fireEvent.change(screen.getByLabelText("Reference point (m) x"), { target: { value: "" } });
    expect(screen.getByRole("alert")).toHaveTextContent(/finite/);
    fireEvent.change(screen.getByLabelText("Reference point (m) x"), { target: { value: "1" } });
    fireEvent.change(screen.getByLabelText("Angular velocity (rad/s) x"), { target: { value: "1e400" } });
    expect(screen.getByRole("alert")).toHaveTextContent(/finite/);
  });
});
