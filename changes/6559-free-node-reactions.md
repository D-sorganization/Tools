---
issue: 6559
summary: "Reject browser support impulses at free nodes before they can hide a falling-chain momentum defect."
next_step: "Keep the separate gravity-kick and tension checks open under #6559."
branch: "astra-tools-labs/6559-free-node-reactions"
---

A stationary unsupported two-node rod could pass all five balance diagnostics when fictitious support impulses exactly cancelled gravity. Validate every impulse against the launch support set. Rejected samples leave accumulated momentum and peaks unchanged.
