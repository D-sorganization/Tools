---
issue: 3271
summary: "Oracle 08 no longer asserts an open-ended wall-clock bound and carries the timing_sensitive marker; the CLI wait loop takes a test-only TestOnlyWaitClock seam (cli_wait_clock module) tested in fake time, including the coincident deadline/cancel/data boundary. The two StrEnum workspace tests now verify behavior in a pre-3.11-pinned subprocess (compatibility shim resolution, facade re-export identity, no stdlib StrEnum binding) instead of scanning source text for the moved enum. timeout/idle_timeout validation now refuses an int beyond float range (e.g. 10**400) with the module's own ValueError instead of leaking OverflowError, so the typed-rejection contract is uniform at the extreme."
next_step: "Independent exact-head review of D-sorganization/Tools#6477 once CI is green"
title: "Idle-Timeout Oracle: Timing Marker, Injectable Wait Clock, and Uniform Timeout Rejection"
branch: "tools3271-timing-marker-idle-clock"
paths: "src/shared/python/ai/adapters/cli_subprocess_runner.py,src/shared/python/ai/adapters/cli_wait_clock.py,src/shared/python/ai/adapters/cli_prompt_delivery.py,src/shared/python/ai/adapters/cli_turn_lifecycle.py,src/shared/python/ai/adapters/claude_code_adapter.py,tests/unit/ai/adapters/test_cli_turn_lifecycle_oracles.py,tests/unit/ai/adapters/test_cli_wait_clock.py,tests/unit/rust/test_ai_backend_workspace.py"
---
