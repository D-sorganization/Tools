---
issue: 5684
summary: "maturin-ai-backend.yml gains a dispatch-only native qualification job that runs the wheel harness on an operator-supplied runner, and the harness now refuses to write evidence for a platform the host does not report."
dl_state: "in_review"
next_step: "Independent exact-head review; native macOS evidence still open on #5684."
title: "Native Wheel Qualification Is Dispatch-Only And Platform-Checked"
branch: "qwen/5684-native-wheel-qualification"
paths: "scripts/qualify_ai_backend_wheel.py,tests/scripts/test_qualify_ai_backend_wheel.py,tests/unit/rust/test_ai_backend_workspace.py,.github/workflows/maturin-ai-backend.yml,docs/development/rust_distribution.md,CLAUDE.md,manuals/tools/manifests/module-inventory.json,manuals/tools/manifests/module-inventory"
---
