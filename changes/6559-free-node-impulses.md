---
issue: 6559
summary: "Reject browser support impulses at free nodes before they can mask a falling-chain momentum defect."
next_step: "Retain the free-fall and supported benchmarks through integration."
branch: "astra-tools-labs/6559-free-node-impulses"
---

ChainBalance snapshots the fixed node indices and checks each impulse against that set. An invalid sample leaves the accumulated support impulse, momentum and peaks unchanged. The RATTLE solver and panel tolerances are unchanged.
