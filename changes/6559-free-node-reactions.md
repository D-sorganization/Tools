---
issue: 6559
summary: "Reject browser support impulses at free nodes before they can hide a falling-chain momentum defect."
next_step: "Keep the separate gravity-kick and tension checks open under #6559."
branch: "astra-tools-labs/6559-free-node-reactions"
---

A stationary unsupported two-node rod could pass all five balance diagnostics when fictitious support impulses exactly cancelled gravity. Validate every impulse against the launch support set. Rejected samples leave accumulated momentum and peaks unchanged.

In the symmetric three-node fixture, each 3-4-5 link carries 2.5 N.
A 0.5 s step requires 3 N·s of vertical reaction at each outer pin.
Moving 1 N·s from each pin to the free centre preserves the total force
and moment but violates the support constraints. Only the unmodified
reaction distribution is accepted.
