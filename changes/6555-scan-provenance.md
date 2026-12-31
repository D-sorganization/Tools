---
issue: 6555
summary: "Separate complete, empty, flagged and incomplete wheel import scans in exported CI evidence."
next_step: "Collect and review both sets of 100 runs and the queue latency evidence before considering promotion."
branch: "astra-tools-labs/6555-scan-provenance"
---

The offline report checks the workflow, job, attempt, head and time window. A repeated run cannot inflate either sample. A successful job with no in-scope files contributes no clean scan. The advisory and workflow settings are unchanged.
