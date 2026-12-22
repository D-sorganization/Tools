---
issue: 6485
summary: "Anchor the 100-run fake-time wait-loop test to each run's clock start, so all 100 runs slice at least once; the test now asserts the slice count instead of silently short-circuiting on an already-exited child"
next_step: "Independent review once CI is green; lane never arms"
branch: "hitman/ud-6485"
paths: "tests/unit/ai/adapters/test_cli_wait_clock.py"
---
