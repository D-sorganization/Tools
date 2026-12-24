---
issue: 6383
summary: "Match the Plane Tilts Python oracle for extreme finite impact gradients and flows, retaining the event rejection floor and both golden pins."
next_step: "Verify the event-section parity tests and pinned outcome maps in CI."
branch: "astra-tools-labs/6383-impact-section-parity"
---

PR #6518 keeps event projection independent of the representability of
the physical time shift. For a one-dimensional gradient of 1e308 and
flow of 1e-309 the projection is exactly zero, while the time shift is
outside float64 and raises RangeError. Callers must not substitute a
zero time shift. The original absolute rejection floor still applies.

At 9e7f02eb3, 108 web tests and 494 Python tests passed. The six scale
pairs come from test_impact_event_section_6383.py. Both the Python
fixture hash and the TypeScript result digest were verified unchanged.
