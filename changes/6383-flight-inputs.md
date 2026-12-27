---
issue: 6383
summary: "Reject explicit nulls in Plane Tilts flight and Auto-Center options before simulating or reporting convergence."
next_step: "Keep testing omitted defaults separately from malformed launch data."
branch: "astra-tools-labs/6383-flight-inputs"
---

The browser kernel now validates the same target, iteration budget and tolerance it uses.
Omitted options keep their defaults. The flight equations, contact conditions and
solver tolerances are unchanged.

Five regressions first reproduced silent substitution of defaults for JSON nulls.
All 114 focused tests then passed. Against Tools `465a7aef4`, all 33,142 samples
from 216 trajectories and all 18 Auto-Center results matched exactly.

The flight sweep crossed speeds of 20, 65 and 100 m/s with elevations of
−0.1, 0, 0.22 and 0.7 rad, spins of 0, 260 and 900 rad/s and axis tilts of
−0.5, 0 and 0.5 rad at azimuth 0.01 rad. Each launch used the default grid
and a 0.005 s step through 0.07 s. The solver sweep used 65 m/s, 0.22 rad
elevation, 260 rad/s, a [−0.4, 0.4] rad bracket, azimuths of −0.02, 0 and
0.02 rad and targets of −2, 0 and 2 m with default options and with a
50-iteration budget and 1e-7 m residual tolerance.
