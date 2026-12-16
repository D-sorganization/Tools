import { fireEvent, render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";

import { UniversalJointLabPanel } from "./UniversalJointLabPanel";

describe("UniversalJointLabPanel", () => {
  it("renders offline controls for joint angle and input rate and updates outputs", () => {
    render(<UniversalJointLabPanel />);

    expect(
      screen.getByRole("region", { name: "Universal-Joint Pendulum Lab" }),
    ).toBeTruthy();

    const angleInput = screen.getByLabelText(/Joint bend angle/i) as HTMLInputElement;
    const rateInput = screen.getByLabelText(/Input angular rate/i) as HTMLInputElement;

    fireEvent.change(angleInput, { target: { value: "30" } });
    fireEvent.change(rateInput, { target: { value: "20" } });

    expect(screen.getByText(/0\.8660/)).toBeTruthy();
    expect(screen.getByText(/1\.1547/)).toBeTruthy();
    expect(screen.queryByText(/E loss/i)).toBeNull();
    expect(screen.queryByText(/L_⊥ \/ L/)).toBeNull();
    expect(screen.queryByText(/Constraint power/i)).toBeNull();
    expect(screen.getByText(/gravity off/i)).toBeTruthy();
    expect(screen.getByText(/wrist-universal-joint\.qmd/)).toBeTruthy();
  });
});
