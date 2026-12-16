---
issue: 5684
summary: "add python -O safe ai_backend wheelhouse manifest verifier (12-cell native matrix, honest OPEN blockers, digest, sidecar and bijection checks; detect-secrets allowlist on synthetic test SHA)"
next_step: "emit a schema_version 2 wheelhouse manifest from maturin-ai-backend.yml and invoke the verifier before artifact upload"
branch: "claude/5684-wheel-manifest-verify"
paths: "scripts/verify_ai_backend_wheel_manifest.py,tests/unit/rust/test_verify_ai_backend_wheel_manifest_5684.py"
---
