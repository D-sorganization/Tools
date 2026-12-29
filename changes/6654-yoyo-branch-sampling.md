---
issue: 6654
summary: "Validate yoyo clocks before immediate clearance, snap both loaded events before sampling and reject nonfinite dense output."
next_step: "Keep launch-domain sign-off on #6558 separate from clock validation."
branch: "astra-tools-labs/6654-clock-validation"
---

Each engine accepts 2 through 100,000 output samples per branch. This caps allocation independently of solver steps. At 4 rad/s inward spin and 0.01 rad/s orbital rate, the browser clearance time previously fell one binary64 spacing short of the 1.6009062862660914 s horizon. Both loaded events now use the resolved stop for the entire time grid. Confirmed slack retains its earlier physical onset.
