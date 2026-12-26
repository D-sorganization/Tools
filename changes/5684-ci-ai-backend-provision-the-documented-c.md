---
issue: 5684
summary: "ci(ai-backend): provision the documented CPython 3.10-3.13 matrix in native-wheel-qualify dispatch runs (qualify step bound to the crate working-directory so the workflow python floor policy sees its declared >=3.10) so a bare authorised native runner can fill all four Python rows without a pre-provisioned dev host (Refs #5684)"
next_step: "Real macOS runner capacity and AI_BACKEND_RECEIPT_HMAC_KEY custody remain owner gates for #5684; provisioning removes the interpreter-availability excuse but does not schedule the job."
branch: "feat/tools-5684-live"
paths: ".github/workflows/maturin-ai-backend.yml,tests/unit/rust/test_ai_backend_workspace.py,docs/development/rust_distribution.md"
---
