---
issue: 6559
summary: "Reject unresolved RATTLE timesteps and preserve gravity displacement near symmetric flight and at subnormal position coefficients in Python and TypeScript."
next_step: "Retain the exact free-fall boundary cases alongside the shared U-drop and whip convergence checks."
branch: "astra-tools-labs/6559-symmetric-flight"
---

At a timestep of 2⁻⁵³⁷ seconds the SHAKE coefficient rounds to zero.
Reject that grid before allocating a trajectory, including a shortened last
step. For the next larger binary64 step under gravity of 8 m/s², the exact
drop rounds to four subnormal units. Scaling an already rounded coefficient
gave eight. Both kernels now evaluate the full product for this range.
The nominal step limit, 50,000-step budget and convergence gates are unchanged.

At 10 m/s² over 0.5 ms, a launch at 0.0025 m/s returns exactly to its
starting height. Separate products left a positive displacement and lost
the negative sign one velocity spacing below that launch. Both engines
now round the complete vertical prediction once when the terms can cancel.
