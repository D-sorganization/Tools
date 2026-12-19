---
issue: 5684
summary: "add python -O safe isolated consumer-environment ai_backend wheel install & required-exports consumption gate with anti-spoof tag checks, fail-closed capacity governance, atomic JSON receipts, and typed errors for corrupt wheel archives and non-iterable required exports"
next_step: "invoke scripts/verify_ai_backend_wheel_install.py on native Windows/macOS runners once board-approved native runner capacity is provisioned"
branch: "agy-lane-3126/5684-wheel-install-gate"
paths: "scripts/verify_ai_backend_wheel_install.py,tests/unit/rust/test_verify_ai_backend_wheel_install.py"
---

The gate now raises `CORRUPT_WHEEL` for an unreadable `.whl` archive instead of leaking `zipfile.BadZipFile` past the CLI's coded-error handler, and materializes `required_exports` from any iterable (rejecting non-iterables and `str`/`bytes` with `INVALID_REQUIRED_EXPORTS`) so a generator can no longer leak a raw `TypeError` from `len()`. Probe fixtures use a non-`/tmp` site-packages path so the bandit B108 gate stays clean.
