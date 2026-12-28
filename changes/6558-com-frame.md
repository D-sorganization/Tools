---
issue: 6558
summary: "Measure yoyo turnaround and conservation in the center-of-mass frame in Python and JavaScript. Reject nonfinite world coordinates."
next_step: "Keep #6558 open for the launch-domain decision and the separate launch energy and slack checks."
branch: "astra-tools-labs/6558-com-frame"
---

A uniform drift adds the same momentum at every sample and the same position offset on both sides of a jump. Applying it only to returned body coordinates keeps the intrinsic measurements unchanged. The regression uses a 5–12–13 triangle at extension, mirrored spins and a loaded branch in each engine.

Each engine passed 240 paired runs with and without drift. Use the regression
geometry, initial angles 0, 1 and −2 rad, hand masses 1 and 3 kg, both spin
signs, tangent rates zero and −ω/8, and drift (2^k, −2^(k−1)) m/s for
k in {−30, −10, 0, 8, 13, 20, 30, 40, 50, 60}. At 17 samples per segment,
the event, conservation report and angular momentum history matched exactly
within each engine. All body samples matched the rounded world transform.
