---
issue: 6524
summary: "Confine AI file tools to explicit workspace roots with bounded reads and listings; Expert Panel th_39415f505c61; non-Codex review required."
---
Validation: RED baseline and Windows write-handle regression; GREEN workspace, malformed-path, limit, access-policy and import suites, Linux-target mypy, Ruff/Black, pre_pr, manual checks and POSIX smoke. Windows pins deny writes/deletes; POSIX uses no-follow descriptors. Remote portable ctypes/type validation fixes retained by rebase. Blocked: matching UpstreamDrift pair, 6526 overlap and independent non-Codex review.
