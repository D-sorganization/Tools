---
issue: 6305
summary: "Make optional-dependency test gates verify the real MCP SDK and compiled ai_backend wheel instead of accepting shadowing test packages or leaked stubs."
dl_state: "in_review"
next_step: "Merge the PR; the next nightly run confirms the suite is green."
branch: "fix/nightly-full-suite-optional-deps"
paths: "tests/calc_backend/test_electrode_advancement_api.py,tests/calc_backend/test_epic_6019_registry_acceptance.py,tests/shared/python/ai/test_rust_adapter_wheel_smoke.py,tests/shared/python/ai/test_rust_adapter_wheel_required_mode.py,tests/shared/python/ai/test_rust_adapter_wheel_smoke_gate.py"
---
