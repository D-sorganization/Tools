---
issue: 5684
summary: "ci(ai-backend): add offline retention-window and staleness gate"
---

Follow-up at review head `cdbb2f30`: the gate now refuses a snapshot that is
missing a declared OS family (`MISSING_OS_FAMILY`) and replaces the runner-label
denylist with an authorized-pool allowlist
(`UNAUTHORIZED_RUNNER_LABEL`), so neither a shortened snapshot nor an unknown
build host can read as compliant native evidence.

Follow-up at review head `7d4a5612`: `_authorized_runner_label` now enforces the
lowercase slug shape its docstring promises, so mixed-case or
separator-carrying labels (`d-sorg-win-Linux`, `d-sorg-win- docker`,
`d-sorg-win-linux/1`) can no longer smuggle a refused token past the token
split. Refused tokens are matched case-insensitively, and an authorized pool
stem requires a non-empty suffix, so a bare trailing hyphen is refused too.

