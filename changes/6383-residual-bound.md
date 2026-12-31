---
issue: 6383
summary: "Check the exact inclusive landing tolerance in both Plane Tilts Auto-Center solvers and the Python replay verifier."
next_step: "Keep the signed endpoint and interior probe regressions when changing the landing model."
branch: "astra-tools-labs/6383-residual-bound"
---

When the measured difference rounds to the tolerance, compare the original landing and target exactly. The solver retains its existing Illinois weights and evaluation budget.
