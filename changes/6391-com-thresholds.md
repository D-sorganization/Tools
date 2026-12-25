---
issue: 6391
summary: "Preserve Screw Axis Lab motion and tracer classifications when a small relative tolerance rounds away before the length or spin scale is applied."
next_step: "Verify both kernels on the shared cutoff fixtures in CI and obtain independent review."
branch: "astra-tools-labs/6391-com-thresholds"
---

The Python and TypeScript kernels now apply the same boundary rules. The shared fixtures include exact equality, subnormal products and physical scales that overflow before the relative factor is applied. Default tolerances are unchanged.
