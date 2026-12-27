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
