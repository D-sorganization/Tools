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

The next advisory covers one more pattern in the same files. The checkout
provides top-level shims for `humanoid_character_builder`, `model_generation`,
`programmatic_pid` and `rotation_transforms`. The wheel ships those packages
under `shared.python`. Use that prefix or a relative import in shared code.
Imports in checkout tests are outside this rule.

[The fix in #3497](https://github.com/D-sorganization/Tools/commit/25c842e5e0421576e4f4a7c4d31ce04e956229b6)
replaced 197 such import statements across 74 production files. Replaying
those files at `d049eb3c3` and at the fix gave 197 and zero warnings
respectively, with zero skips. Each statement counts once, even if it
imports several of these roots. When comparing runs, separate the original
`src`-only scans from runs that also checked shims using the run's head SHA.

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

## Counting observed scans

Use `python -m scripts.ci.wheel_observations < observations.jsonl` to summarize
a local export. Supply one JSON object per line with three fields.

- `run` is the Actions workflow run from `repos/{owner}/{repo}/actions/runs/{run_id}`.
- `job` is that attempt's `quality-gate` job from `repos/{owner}/{repo}/actions/jobs/{job_id}`.
- `summaries` is a list of all raw, timestamped lines containing
  ` wheel_import_advisory scanned=` from that job's log. Pass an empty list
  when the summary is absent. Keep raw logs and exports out of Git.

Select one attempt per run before exporting. The report rejects duplicate
run or job IDs and mismatched heads or attempts. The exporter must pair logs
with the correct job. The report checks that the step ran within the completed
job and the summary appeared during the step. These timestamps cannot
authenticate a log.

The report marks a run `incomplete` if the job is unfinished, the step
failed, the timing falls outside either window or any file was skipped.
Missing or duplicate steps and summaries also count as incomplete. A
complete scan with no in-scope files is `empty`. Only nonempty scans
without warnings appear in `clean`. Review `flagged` runs individually
for repeat defects.

The nearest-rank p95 uses job start minus job creation time for every
observed quality job, including incomplete scans. It measures queue delay
for this job only. It cannot establish the incremental cost of the pilot
or count false blocks. There is no automatic promotion decision.

In a replay of two jobs from 2026-12-29, [PR run 52494020536](https://github.com/D-sorganization/Tools/actions/runs/52494020536/job/162399065138)
scanned two files without warnings after a two-second wait.
[Merge-group run 52490436535](https://github.com/D-sorganization/Tools/actions/runs/52490436535/job/162386933825)
waited three seconds and scanned zero files. Both steps succeeded. Only the
PR supplied a clean scan. This sample does not qualify the rollout.
