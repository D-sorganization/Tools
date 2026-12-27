---
issue: 6559
summary: "Report all five peak RATTLE errors in Python and check support impulse and whip amplification under independent refinement of the shared meshes in both engines."
---

PR #6597 checked ten cases in optimized Python and the compiled browser kernel.
Each mesh refinement kept the original timestep, and each timestep refinement
kept the original mesh. The 24-link baseline, half step and 48-link mesh gave
tapered-to-uniform peak tip speed ratios of 1.2312616954, 1.2312619748 and
1.2311685302 respectively. Across both the 20- and 24-link sweeps, the largest
absolute difference between engines was below 1.34e-14.

The largest relative change in the U-drop impulse vector was 0.8215% under
mesh doubling. Across free fall, the three U-drops and six matched-work cases,
the maximum normalized errors in either engine were below 3.266e-7 for energy,
1.263e-13 for linear momentum and 1.231e-14 for angular momentum. Relative link
drift stayed below 5.001e-13 and scaled tangency error below 5.594e-16.
