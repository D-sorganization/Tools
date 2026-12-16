---
issue: 6019
summary: "registry catalog merge-synced onto main; units literal trimmed to 500-LOC budget; OpenAPI baseline regenerated against CI-pinned fastapi 0.168.1/pydantic 2.14.4; pressure-drop-v2 provenance expectations pinned to 'provisional' per the weakest-by-default honesty rule"
---

Merge-sync of origin/main (66f0adb8) into codex/6019-pressure-drop-v2 conflicted
only in generated artifacts (module-inventory index + calc-backend shard + the
OpenAPI baseline fixture); all three were regenerated rather than hand-merged.

Post-merge CI alignment:

- `file-size-budget` red at 629a3f034: `registry/catalog.py` reached 501 LOC once
  main's entries joined the v2 registrations. The flow-rate `units` literal was
  collapsed to one canonical ruff-formatted line (496 LOC, values unchanged).
- `test_openapi_document_byte_identical_to_baseline` red at 73ff64123: the
  fixture must be produced by the toolchain CI resolves (fastapi 0.168.1,
  pydantic 2.14.4); regeneration in that pinned environment differs from the
  host's older stack only in the `PressureDropRequestV2` schema block.
- `test_v2_mcp_matches_rest_and_laminar_pressure_drop` and the stdio probe
  asserted `provenance.calculation_status == "verified-unapproved"`, which main's
  weakest-by-default rule (#6191 finding 1) no longer grants to an entry with no
  bound formula ids; both now pin `"provisional"`.

