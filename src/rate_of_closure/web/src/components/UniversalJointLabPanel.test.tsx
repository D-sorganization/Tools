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

  it("drives the gimbal triad from its own outer-angle control, not the Cardan bend or phase", () => {
    render(<UniversalJointLabPanel />);
    const vertical = () =>
      screen.getByLabelText("Vertical constraint torque λ cos φ / I₁").textContent;
    const lambda = () => screen.getByLabelText("Constraint torque λ / I₁").textContent;

    // The Cardan input phase is θ, so it cannot be confused with the gimbal φ.
    expect(screen.getByLabelText(/Input shaft phase θ/i)).toBeTruthy();
    expect(screen.queryByLabelText(/Input phase φ/i)).toBeNull();

    const before = vertical();
    fireEvent.change(screen.getByLabelText(/Joint bend angle/i), { target: { value: "60" } });
    fireEvent.change(screen.getByLabelText(/Input shaft phase θ/i), { target: { value: "90" } });
    expect(vertical()).toBe(before);

    // λ cos φ follows the gimbal outer angle φ; λ itself is independent of φ.
    const lambdaBefore = lambda();
    fireEvent.change(screen.getByLabelText(/Gimbal outer angle φ/i), { target: { value: "60" } });
    expect(vertical()).not.toBe(before);
    expect(lambda()).toBe(lambdaBefore);
  });
});
