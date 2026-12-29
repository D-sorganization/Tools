---
issue: 6558
summary: "Preserve the requested stop time in loaded yo-yo runs in Python and JavaScript."
next_step: "Resolve the separate loaded launch range decision recorded in #6580."
branch: "astra-tools-labs/6558-loaded-clock"
---

Both engines now preserve the supplied stop time in seconds. They still use the solver clock for earlier events and reject positive intervals that collapse to zero when scaled.

The browser checks outward motion before accepting a turnaround. An inward step can round to full length at both endpoints without another impact.
