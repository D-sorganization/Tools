---
issue: 3293
summary: "Pre-push mypy hook now runs the merge-base-scoped scripts.pre_pr --mypy-only delta with CI parity flags (--follow-imports=silent, --platform=linux, mypy==1.15.0 numpy-compat floor) instead of mirrors-mypy --follow-imports=skip over every src/ file in the push range"
dl_state: "in_review"
next_step: "Merge this Tools PR; it closes D-sorganization/Repository_Management#3293"
branch: "fix/3293-prepush-mypy-scope-12250002"
---
