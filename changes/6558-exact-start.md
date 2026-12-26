---
issue: 6558
summary: "Preserve positive travel near full extension and hand clearance in the yoyo solvers."
next_step: "Verify the 16 mirrored zero-tension event cases in the merge queue."
branch: "astra-tools-labs/6558-exact-start"
---

Immediate events require actual contact. The JavaScript landing search resolves short flights down to machine precision in scaled time. Neither the dynamics nor the declared acceptance tolerances changed.

Replay grid for #6578 used 1 kg per body, L in {0.25, 1, 4} m, a = L/32,
I = 1.5 kg × a², zero orbital rate and axle spin ±(1 m/s)/a. Both directions
started L × 2^-k inside the corresponding boundary for k in {35, 39, 40, 41,
42, 44, 46}. Each launch used three samples per branch with horizons at half
the exact travel time and at (L/V)/32. Both solvers passed conservation and
agreed on all 84 pre-event horizons and 84 positive event times within
6.47 × 10^-27 in L/V units of the analytic result.
