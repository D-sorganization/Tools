---
issue: 5684
summary: "ci(ai-backend): add offline retention-window and staleness gate"
---

Follow-up at review head `cdbb2f30`: the gate now refuses a snapshot that is
missing a declared OS family (`MISSING_OS_FAMILY`) and replaces the runner-label
denylist with an authorized-pool allowlist
(`UNAUTHORIZED_RUNNER_LABEL`), so neither a shortened snapshot nor an unknown
build host can read as compliant native evidence.

