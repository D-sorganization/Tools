---
issue: 6559
summary: "Measure peak conservation and constraint errors throughout each browser RATTLE benchmark."
---

The browser now checks the same five dimensionless errors as the Python solver. The whip reports the larger error from its uniform and tapered runs for each metric. Newton-SHAKE now checks the full squared-length error against the existing limit.

PR #6588 covers browser conservation after the Python kernel, shared fixtures and benchmark horizons landed separately. In the shared 24-link whip run and its independent timestep and mesh refinements, amplification stayed above 1.231. The largest relative change in U-drop impulse was below 0.821%. The panel excludes the legacy movement optimizer from this implementation.
