---
issue: 6388
summary: "Node-free WSCG ci_metrics raw-array recompute verifier: recomputes all five A1 ci_metrics from the frame arrays (contracts.ts never checked det_r_max_err, orthogonality_max_err or targetward_dot against the frames), checks pins and agreement tolerances from settings JSON, and re-derives payload_sha256 from ECMAScript-canonical JSON"
branch: "claude/6388-wscg-ci-metrics-recompute"
paths: "scripts/wscg/verify_wscg_ci_metrics.py,scripts/wscg/wscg_ci_metrics_settings.json,tests/unit/wscg/test_wscg_ci_metrics_6388.py"
---
