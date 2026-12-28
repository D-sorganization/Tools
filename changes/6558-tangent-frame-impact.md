---
issue: 6558
summary: "Compute full-extension Yo-Yo impulse components in the tangent frame before rotating nearly equal rates in Python and JavaScript."
next_step: "Verify CI and independent review on the submitted head. The loaded launch-domain decision in #6580 remains separate."
branch: "astra-tools-labs/6558-tangent-frame-impact"
---

For a 5–12–13 triangle, radial speed is 60/13 times the rotation-rate gap. Opposite rates of 144 and −25 rad/s yield 780 m/s and exactly zero tangential speed. Each engine passed 1,428 exact radial pairs across scale factors 2^-8 to 2^8, two masses, both directions, three initial angles and seven rate pairs. Tangential speeds agreed across the jump within each engine and lay within one floating-point step of the rational reference.
