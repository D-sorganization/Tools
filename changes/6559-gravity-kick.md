---
issue: 6559
summary: "Preserve free-flight gravity impulses and ballistic displacement through cancellation in the Python and browser RATTLE predictors."
next_step: "Review the remaining support and benchmark parity slices before closing #6559."
branch: "astra-tools-labs/6559-gravity-kick"
---

With unit gravity, start a free horizontal rod at vertical speed 1 m/s and
height −2⁻⁵³ m. Over 2⁻⁵³ s the exact speed is 1 − 2⁻⁵³ m/s and the height
is −2⁻¹⁰⁷ m. Each separate half-kick rounded back to 1 in the browser.
For a symmetric apex crossing at height 1 + 2⁻⁵² m, speed 2⁻²⁷ m/s and step
2⁻²⁶ s, sequential additions in Python raised the rod one spacing instead of
returning to the same height.

Both engines matched rational free-flight states with zero tension in 931
cases. For each speed ±2ᵉ m/s with e from −100 through 40 and gravity 0.25, 1
or 4 m/s², use one downward velocity spacing divided by gravity for the step
and cancel the initial height with the linear drift. Also test 85 symmetric
apex crossings with steps 2⁻⁹⁰ through 2⁻⁶ s and unit gravity.

The shared U-drop peak energy residual changed from 1.2127756895486406e-8
to 1.2127753204799923e-8. Independently summing absolute gravitational
and kinetic energy as exact fractions of the recorded binary64 values at all
1,598 samples gives a peak of 1.2127753207466157e-8 at sample 1,597. The
relative difference is 2.20e-10, within the existing 1e-9 fixture tolerance.
