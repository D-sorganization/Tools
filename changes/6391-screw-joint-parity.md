---
issue: 6391
summary: "Preserve second-order screw joint derivatives at extreme time scales and reject malformed joint names and sparse vector samples."
next_step: "Verify the TypeScript kernel against the shared Python fixture in CI."
branch: "astra-tools-labs/6391-joint-parity"
---

PR #6517 preserves the three-sample derivative in the Screw Axis Lab and
the swing overlay. A path [t, -2t, 3t] must have velocity [1, -2, 3] at
both endpoints and the centre for spacings of 2^360 and 2^-360 seconds.
The nonuniform quadratic case also checks the endpoint weights exactly.
Missing samples and unrepresentable stencil weights raise RangeError.

At implementation commit 64871808d, 112 web tests and 225 Python tests
passed. Independent review reproduced ten failures against the old kernel.
The shared fixture and its numerical tolerances are unchanged.
