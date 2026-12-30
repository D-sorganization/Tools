---
issue: 6559
summary: "Reject RATTLE steps whose position coefficient rounds to zero, including a shortened final step."
next_step: "Keep the Python and browser timestep domains aligned when changing the grid."
branch: "astra-tools-labs/6559-step-coefficient"
---

The nominal step limit and the 50,000-step budget are unchanged. Python now checks the final step before allocating a trajectory. At a step of 2⁻⁵³⁷ seconds the coefficient rounds to zero. The next larger binary64 step preserves one unit of subnormal displacement under unit gravity.
