---
issue: 6522
summary: "6522a: versioned approval-safe chat wire contract and replay fixtures; Expert Panel th_39415f505c61. Turn runner 6522b remains out of scope."
---
Validation: red commit bb344cb6b (3 failures), green focused protocol/router/native/terminal/public-contract suite (46 passed); versioned golden lifecycle verifies duplicate decisions, stale/version/type rejection, redaction, and terminal results. Refs #6522; no turn-runner implementation or web UI changes.
CI: annotate the synthetic redaction fixture and exact-mask assertion as test-only detect-secrets false positives; targeted scan returns no findings and scanner rules remain intact.
Hardening: wire redaction now masks compound/camel-cased credential keys, tuple containers and inline bearer tokens, and approval callbacks receive an isolated ApprovalContext, so a returned complete frame is refused instead of dropped.
Orphan settlement: after an approval callback returns (success, error or disconnect), every call it opened is settled with an error tool_result while no stream is running, so the turn can finish and the next send/new_session works; red-first tests cover an opened running call and a later invalid frame.
