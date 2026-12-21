---
issue: 3271
summary: "Oracle 08 no longer asserts an open-ended wall-clock bound and carries the timing_sensitive marker; the CLI wait loop takes a test-only TestOnlyWaitClock seam (cli_wait_clock module) tested in fake time, including the coincident deadline/cancel/data boundary."
next_step: "Open PR referencing D-sorganization/Repository_Management#3271"
title: "Idle-Timeout Oracle: Timing Marker and Injectable Wait Clock"
branch: "tools3271-timing-marker-idle-clock"
paths: "src/shared/python/ai/adapters/cli_subprocess_runner.py,src/shared/python/ai/adapters/cli_wait_clock.py,src/shared/python/ai/adapters/cli_turn_lifecycle.py,src/shared/python/ai/adapters/claude_code_adapter.py,tests/unit/ai/adapters/test_cli_turn_lifecycle_oracles.py,tests/unit/ai/adapters/test_cli_wait_clock.py,tests/unit/rust/test_ai_backend_workspace.py"
---
