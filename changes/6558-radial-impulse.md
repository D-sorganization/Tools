---
issue: 6558
summary: "Preserve signed full-extension impact speeds for nearly equal axle and tangent rates in Python and JavaScript."
next_step: "Verify independent exact-head review and CI. The loaded launch range conflict in #6580 remains open."
owner: "codex"
branch: "astra-tools-labs/6558-radial-impulse"
paths: "src/astronaut_yoyo,tests/astronaut_yoyo"
---

The 5–12–13 triangle gives outward speed 60/13 times the rate gap. Use the tangent frame before rotating and pass SI rates directly to the elastic attachment. Tested both signs and exact cancellation of orbital momentum. No controls, tolerances or launch limits changed.

For independent reproduction, set (a, L) = (5, 12) × 2ᵏ m for k = −8 through 8. Use axle inertia a² kg m² with a expressed in metres, axle mass 1 kg, hand mass 1 or 80 kg, and initial angles 0, 0.75 and −1.5 rad. Start at L with both signs of (ω, θ′) = (1 + n × 2⁻⁵², 1) for n = 1, 2, 3, 7, 13 and 64 or (144, −25) rad/s. Use three samples and a 2⁻⁶⁰ s horizon.

Rotate (L, side × a) and (−side × a × ω, L × θ′) by the rational rotation (cos, sin) = (3/5, 4/5). Divide their dot and cross products by 13 × 2ᵏ m using exact fractions. For all 1,428 launches per engine, both reported radial components matched the rounded reference with opposite signs. Tangential components agreed across the jump and differed from the reference by at most one floating-point step. The pure radial cases had exactly zero tangential velocity.
