// @vitest-environment jsdom

import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { PuttingPanel } from "./PuttingPanel";

function setInput(name: string, value: number) {
  const field = screen.getByRole("textbox", { name });
  fireEvent.change(field, { target: { value: String(value) } });
  fireEvent.blur(field);
}

function row(name: RegExp) {
  return screen.getByRole("button", { name });
}

// Use the same library blade, flat stimp-10 green and 3 m target as the
// Python PuttingTab gates. Read the actual labels after the impact solve.
describe("Putting results on the Qt and React tabs", () => {
  it("leaves a square centred stroke neutral, including signed zero", () => {
    render(<PuttingPanel />);
    expect(row(/^Start Line/)).toHaveAccessibleName(
      "Start Line 0.00° (on the target line)",
    );
    expect(row(/^Entry Angle/)).toHaveAccessibleName(
      "Entry Angle 0.00° (on the target line)",
    );
    expect(row(/^Face Twist/)).toHaveAccessibleName(
      "Face Twist At Impact 0.000° (centred strike)",
    );
  });

  it.each([
    [-20, "closed"],
    [20, "open"],
  ] as const)("names the twist for a %i mm toe offset", (offset, side) => {
    render(<PuttingPanel />);
    setInput("Strike toward toe mm", offset);
    expect(row(/^Face Twist/)).toHaveAccessibleName(
      `Face Twist At Impact 0.080° ${side}`,
    );
  });

  it.each([
    [-2, "left"],
    [2, "right"],
  ] as const)("keeps a flat putt on the %i° aim line", (aim, side) => {
    render(<PuttingPanel />);
    setInput("Aim °", aim);
    expect(row(/^Start Line/)).toHaveAccessibleName(`Start Line 2.00° ${side}`);
    expect(row(/^Entry Angle/)).toHaveAccessibleName(
      `Entry Angle 2.00° ${side}`,
    );
  });

  it("distinguishes the entry direction from the start on the reference cross-slope", () => {
    const { rerender } = render(<PuttingPanel />);
    setInput("Slope grade %", 2);
    expect(row(/^Entry Angle/)).toHaveAccessibleName("Entry Angle 11.59° left");
    expect(row(/^Apex Break/)).toHaveAccessibleName(
      "Apex Break 0.93 yd at 4.81 yd",
    );
    rerender(<PuttingPanel distanceUnit="m" />);
    expect(row(/^Apex Break/)).toHaveAccessibleName(
      "Apex Break 0.85 m at 4.40 m",
    );
  });

  it("keeps signed sub-millimetre margins visible on either side of capture", () => {
    render(<PuttingPanel />);
    expect(row(/^Capture Margin/)).toHaveTextContent(
      "-0.4 mm of 0.0 mm effective radius",
    );
    setInput("Clubhead speed m/s", 1.55);
    expect(row(/^Capture Margin/)).toHaveTextContent(
      "+0.6 mm of 44.2 mm effective radius",
    );
  });
});
