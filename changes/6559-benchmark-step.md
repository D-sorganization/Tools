---
issue: 6559
summary: "Apply the canonical RATTLE timestep limit to all three falling-chain browser benchmarks."
next_step: "Keep the nominal timestep boundary covered in both engines, including shorter observation windows."
branch: "astra-tools-labs/6559-benchmark-step"
---

The three browser benchmarks now reject nominal timesteps above 0.02 s before shortening the final step. Both engines accept 0.02 s and its preceding binary64 neighbour. The raw one-step API and convergence limits are unchanged.
