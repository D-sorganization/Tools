---
issue: 6559
summary: "Keep the browser RATTLE ledger unchanged when a state is invalid or an accumulated impulse or diagnostic overflows."
---

State validation now runs before indexing. The balance commits expected momentum, support totals, peak errors and the previous state only after the entire sample succeeds.
