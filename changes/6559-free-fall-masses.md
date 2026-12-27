---
issue: 6559
summary: "Give each free-fall node half of each adjacent link\u2019s mass in the browser, matching the canonical Python mesh."
branch: "astra-tools-labs/6559-free-fall-masses"
---

Uniform gravity makes both equal-node and half-link meshes fall with zero
tension. The shared test now checks the solver inputs. For a 1 kg chain
with eight equal links, the endpoints each carry 1/16 kg and the seven
interior nodes each carry 1/8 kg.

For 81 straight chains, one step at g = 4 m/s² and dt = 1/64 s gave an
exact drop of 1/2048 m and vertical velocity of −1/16 m/s at every node.
The Python and browser solvers matched the analytical masses, positions,
velocities and zero tensions across all cases.

PR #6601 used link counts 1, 2, 3, 4, 5, 8, 16, 32 and 64. For each
count N, the sweep crossed link lengths 1/16, 1/2 and 2 m with link
masses 1/4, 1 and 8 kg. To reproduce a case, set total length and mass
to N times the corresponding link values and run for one timestep.
The endpoint masses must each equal half a link mass. Every interior
mass must equal a full link mass. All expected values are binary fractions.

At 876fc12f5 the production build and all 80 desktop and narrow Playwright
checks passed locally with one worker and the installed Chrome. The two
falling-chain suites passed 70 Python and 38 browser tests, including the
independent mesh and timestep refinements. These local results supplement
the separate fleet visual evidence job.
