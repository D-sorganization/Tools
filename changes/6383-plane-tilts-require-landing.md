---
issue: 6383
summary: "Require an interpolated ground contact for every Plane Tilts Auto-Center trial and reject airborne timeouts."
next_step: "Wire the validated flight tracer and v1 share codec into the lab."
branch: "astra-tools-labs/6383-require-landing"
---

PR #6512 preserves the integrator's contact event separately from sampled
height. Consumers must check `landed` before presenting a landing and handle
`AUTO_CENTER_NO_LANDING` without applying a trial tilt. An airborne point
can have exactly zero lateral displacement, even at a bracket endpoint.

The three regression cases failed before the fix. The focused web suites
passed 209 tests across 15 files, including the shared impact-map fixture.
The Python Screw Axis and Plane Tilts suites passed 604 tests.
