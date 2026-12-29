---
issue: 6555
summary: "Warn on checkout-only imports in shared wheel modules during pull requests and merge queue runs."
next_step: "Measure at least 100 PR and 100 merge-group runs before considering promotion. Keep all prose and blocking gates unchanged."
branch: "astra-tools-labs/6555-advisory"
---

Tools-only Python pilot. See docs/development/wheel-import-advisory.md for review evidence, replay and rollback.

End-to-end replay for #6576 passed the historical benchmark, a clean module
with a space in its filename and a symlink through the NUL-delimited CLI.
The process returned zero, warned at lines 29 and 30, and counted the symlink
as skipped. The 30-commit diff from 62b76f5ea to a2238ce1d scanned 15 modules
with zero warnings and zero skips. Neither replay counts as a live rollout run.
