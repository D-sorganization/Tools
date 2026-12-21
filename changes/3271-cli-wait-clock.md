---
issue: 3271
summary: "Oracle 08 no longer asserts an open-ended wall-clock bound and carries the timing_sensitive marker; the CLI wait loop takes a WaitSliceClock seam tested in fake time."
next_step: "Open PR referencing D-sorganization/Repository_Management#3271"
title: "Idle-Timeout Oracle: Timing Marker and Injectable Wait Clock"
branch: "tools3271-timing-marker-idle-clock"
paths: "src/shared/python/ai/adapters/cli_subprocess_runner.py,src/shared/python/ai/adapters/cli_turn_lifecycle.py,src/shared/python/ai/adapters/claude_code_adapter.py,tests/unit/ai/adapters/test_cli_turn_lifecycle_oracles.py,tests/unit/ai/adapters/test_cli_wait_clock.py"
---
