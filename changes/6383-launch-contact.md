---
issue: 6383
summary: "Resolve the descending return of upward Plane Tilts shots within the last RK4 step, including flights shorter than one step."
branch: "astra-tools-labs/6383-launch-contact"
---

Flight tracing and Auto-Center now use the physical launch plane for rising shots. Refinement uses the existing acceleration model and counts against the shared step budget. Flat and descending shots and custom contact surfaces retain their prior behavior.

For a spinless launch at g/256 m/s with sin(elevation) = 1/2, the flight lasts
1/256 s. A 6 ms step previously produced 97.4 ns. The regression checks the
descending root, both horizontal coordinates, contact at the time limit and
Auto-Center's lateral target. A trajectory with no resolvable airborne height
or too few RK4 evaluations remaining now raises a range error.

Independent checks covered 3,360 gravity-only flights and 90 spinless flights
with quadratic drag. For the latter, SciPy DOP853 started with a step of
min(0.001 s, initial vertical speed / (2g)). Each solve required positive
altitude before the event and negative vertical speed at contact to exclude
the launch root. Maximum differences were 2.23e-13 s and 2.73e-12 m.
