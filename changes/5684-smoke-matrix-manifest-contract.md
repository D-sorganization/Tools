---
issue: 5684
summary: "add python -O safe ai_backend native smoke matrix manifest producer (12-cell schema_version 2, honest OPEN blockers, non-spoofing, forbidden runner labels, monotonic merge across CI legs; output verified by verify_ai_backend_wheel_manifest)"
next_step: "wire scripts/ai_backend_smoke_matrix.py into maturin-ai-backend.yml legs and verify the merged manifest before retention"
branch: "claude/5684-smoke-matrix-manifest"
paths: "scripts/ai_backend_smoke_matrix.py,tests/unit/rust/test_ai_backend_smoke_matrix_5684.py"
---
