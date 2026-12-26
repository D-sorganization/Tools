---
issue: 6559
summary: "Keep the browser RATTLE ledger unchanged when a state is invalid or an accumulated impulse or diagnostic overflows."
---

State validation now runs before indexing. The balance commits expected momentum, support totals, peak errors and the previous state only after the entire sample succeeds.

PR #6594 covers a vertical two-node rod with weight 8 N and a step of 2^1020 s. The support adds 2^1023 N·s per step and cancels gravity exactly. The second support total overflows even though the net impulse is zero. The regression checks that the ledger rejects that step and retains the first total. All 27 falling-chain browser tests passed.
