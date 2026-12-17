---
issue: 6415
summary: "Add a python -O-safe WSCG physics-test gate enforcing KKT/ZTCF assertion substance, determinism, and no stale Vitest artifacts"
---

Slice 4 of Tools#6415. An exact-head review of `bc677b42` found three
blocking defects, all fixed here with failing-first tests:

- only numeric matchers whose `expect(...)` argument is literal-only are
  discounted as trivial stubs, and the discount is attributed to a counted
  matcher, so constant-vs-constant stubs fail and `.toBe(1)` smoke stubs no
  longer discount real assertions;
- comment stripping now skips string and template literals, so a `//` or
  `/*` inside a string cannot hide `Math.random()` / `Date.now()`;
- unreadable `*.test.ts` files raise `UNREADABLE_TEST_FILE`, so the CLI
  exits 2 with a coded message instead of a `UnicodeDecodeError` traceback.

Wiring the gate into the workflow stays deferred until the shipped
`tests/web/wscg_explorer` suite carries a KKT/A2 token.
