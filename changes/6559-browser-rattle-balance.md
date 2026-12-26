---
issue: 6559
summary: "Measure peak conservation and constraint errors throughout each browser RATTLE benchmark."
---

The browser now checks the same five dimensionless errors as the Python solver. The whip reports the larger error from its uniform and tapered runs for each metric. Newton-SHAKE now checks the full squared-length error against the existing limit.
