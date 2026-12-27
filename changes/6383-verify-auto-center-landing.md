---
issue: 6383
summary: "Reject Plane Tilts Auto-Center records that miss the requested target or report impossible probe counts."
next_step: "Check the Python oracle against future browser landing fixtures."
branch: "astra-tools-labs/6383-verify-landing"
---

The verifier checks both reported and recomputed residuals at the requested tolerance. It validates endpoint and iteration bounds without replaying the probe sequence. Solver tolerances and flight physics are unchanged.
