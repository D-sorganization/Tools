# Shared Python wheel import advisory

## Review evidence

A snapshot of the 45 most recently opened Tools PRs through #6575 on
2026-12-26 contained 30 change requests on 15 PRs. These are review counts,
including repeated reviews of the same commit. They do not count unique defects.

- **Import boundaries.** [#6562](https://github.com/D-sorganization/Tools/pull/6562)
  at `488becab9` failed a clean wheel import. The shared benchmark module
  imported from the checkout's `src` directory. The package discovery roots in
  `pyproject.toml` put `shared` in the wheel and omit the `src` namespace.
  [#6560](https://github.com/D-sorganization/Tools/pull/6560) at `982c4fef0`
  checked a different module from the one its consumers loaded. The latter
  requires a downstream import test that checks module provenance.
- **Numeric validation.** [#6552](https://github.com/D-sorganization/Tools/pull/6552)
  at `848f6e36b` converted booleans before validation. Determining which
  conversions are valid requires the input contract.
- **Event boundaries.** [#6568](https://github.com/D-sorganization/Tools/pull/6568)
  at `717976cee` and `47fa77672` missed horizon and initial-contact behavior.
  Use physics fixtures for those cases.

The first pilot targets only the eager wheel imports seen in #6562.
It checks direct module-body imports in changed production Python files under
`src/shared/python`. Guarded, nested, dynamic and relative imports are outside
its scope. Clean-install tests remain necessary.

## Replay and rollout

Run the production scan without importing candidate modules.

```sh
git ls-files -z -- src/shared/python | python -m scripts.ci.wheel_import_advisory
```

At `a2238ce1d`, 1,179 files yielded zero warnings and zero skips in 2.43 s.
The historical `src/shared/python/falling_chain/benchmarks.py` from `488becab9`
yielded warnings on lines 29 and 30. These local measurements are separate
from the live rollout.

CI Standard records files scanned, warning count, skipped files and elapsed
seconds in the advisory step. For each event type, retain run IDs and compare
queue latency against the pre-pilot baseline. Review warnings against clean
wheel imports. Count repeat violations and review escapes separately. Exclude
incomplete scans from clean evidence and investigate any timeouts or skips.
Set the repository variable `DISABLE_WHEEL_IMPORT_ADVISORY` to `true` to
disable just this step.

Keep the pilot advisory until the #6555 evaluation covers at least 100 PR and
100 merge-group runs with zero false blocks and p95 queue latency under two
minutes. The Tools pilot has retired zero prose lines or tokens. Any promotion
requires a separate decision with the corresponding prose change.
