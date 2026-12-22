---
issue: 6480
summary: "Widen test_timeout_path_never_reads_wall_clock to a clock whitelist: rejects time.perf_counter, aliased module imports and from-time-import bindings, and forbids any clock read inside a function body so the wait path can only reach time through the injected seam"
next_step: "Reviewer arms the PR once CI is green; lane never arms"
branch: "e2e-Tools-6480"
paths: "tests/unit/ai/adapters/test_cli_wait_clock.py"
---
