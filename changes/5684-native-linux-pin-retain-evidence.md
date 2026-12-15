---
issue: 5684
summary: "Pin ai_backend Linux wheel jobs to the Linux X64 fleet runner and retain other-platform native wheel evidence across workstation runs."
dl_state: "in_review"
next_step: "Collect native macOS evidence for all four interpreters to close #5684."
branch: "fix/5684-native-linux-pin-retain-evidence"
paths: ".github/workflows/maturin-ai-backend.yml,scripts/qualify_ai_backend_wheel.py,tests/scripts/test_qualify_ai_backend_wheel.py,tests/unit/rust/test_ai_backend_workspace.py,CLAUDE.md,docs/development/rust_distribution.md"
---
