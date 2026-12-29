---
issue: 6559
summary: "Preserve the launch masses and prescribed lengths when browser RATTLE diagnostics share input arrays with another run."
next_step: "Keep the separate ballistic predictor and step validation work under #6559."
branch: "astra-tools-labs/6559-launch-topology"
---

Reusing the caller’s mesh arrays could hide a 50% link stretch or a 2 N·s support impulse deficit. ChainBalance now snapshots all three topology arrays once per run. Exact two-node fixtures check drift and both momentum residuals without changing the solver or acceptance thresholds.
