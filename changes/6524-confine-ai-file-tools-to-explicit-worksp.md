---
issue: 6524
summary: "Confine AI file tools to explicit workspace roots with bounded reads and listings; Expert Panel th_39415f505c61; non-Codex review required."
---
Validation: red baseline (9 failures), green Windows suite (23 passed), Ruff/Black/mypy and manual governance checks. Windows ancestor handles prevent swaps during read/list IO; POSIX uses no-follow directory descriptors.
Validation follow-up: platform-only open flags are obtained dynamically (no fallback) so the Windows pre-push mypy environment can also check the POSIX backend.
Platform flags use the OS namespace without a permissive default; Ruff and Windows mypy both validate this branch.
Follow-up RED: an extra Windows regression demonstrates that a pinned directory still admitted GENERIC_WRITE handles capable of changing reparse data.
Follow-up GREEN: Windows pins now permit read sharing only, preventing reparse writes as well as swaps; regression passes with all workspace/policy/import tests.
