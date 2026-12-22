---
issue: 6485
summary: "Anchor the hundred-run fake-time loop's exit instant to each run's clock start and assert every run slices at least once, so the deadline/idle loop test no longer short-circuits 49 of 50 even runs"
next_step: "Reviewer arms the PR once CI is green; lane never arms"
branch: "e2e-Tools-6485"
paths: "tests/unit/ai/adapters/test_cli_wait_clock.py"
---
