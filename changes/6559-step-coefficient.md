---
issue: 6559
summary: "Reject unresolved RATTLE timesteps and round gravity displacement once for subnormal position coefficients in Python and TypeScript."
next_step: "Retain the exact free-fall boundary cases alongside the shared U-drop and whip convergence checks."
branch: "astra-tools-labs/6559-gravity-displacement"
---

At a timestep of 2⁻⁵³⁷ seconds the SHAKE coefficient rounds to zero.
Reject that grid before allocating a trajectory, including a shortened last
step. For the next larger binary64 step under gravity of 8 m/s², the exact
drop rounds to four subnormal units. Scaling an already rounded coefficient
gave eight. Both kernels now evaluate the full product for this range.
The nominal step limit, 50,000-step budget and convergence gates are unchanged.
