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

A follow-up exact-head review of `fdc77ec3` found two remaining gaps, fixed
here with failing-first tests:

- comment stripping now also skips regex literals (a `/` after anything
  but an operand opens one), so `/\/*$/` or `/^https:\/\//` can no longer
  erase code and hide `Math.random()` / `Date.now()`;
- a numeric matcher is attributed to the nearest `expect(`/`expect.soft(`
  through any `.not` / `.resolves` / `.rejects` chain, only the first
  argument is inspected, and literal arrays, objects, template strings and
  an empty subject count as constants, so those stubs are rejected; the
  attribution is now linear instead of quadratic for `.not` chains.

A probe of that attribution found the opposite error: a literal subject
against a computed bound (`expect(0).toBeLessThan(residual)`) was
discounted as a stub, which could reject a valid suite. A matcher is now
discounted only when both the subject and the expected argument are
literal, pinned by failing-first tests.

Nested template literals were still a hole of the same comment-stripping
family: in `` `a${ `//` }b` `` the inner backtick ended the outer literal
early, so the marker was read as a comment and erased the code that
followed. Interpolations are now scanned as code with brace matching, so
nested templates and strings cannot end the literal early, pinned by
failing-first tests for both the determinism ban and the assertion count.

Wiring the gate into the workflow stays deferred until the shipped
`tests/web/wscg_explorer` suite carries a KKT/A2 token.
