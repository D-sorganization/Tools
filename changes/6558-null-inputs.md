---
issue: 6558
summary: "Reject null numeric launch options in the browser yoyo solver while preserving omitted defaults and automatic wrap selection."
next_step: "Keep the loaded launch domain open for the decision described in #6580."
branch: "astra-tools-labs/6558-null-inputs"
---

JSON serialization turns nonfinite numbers into null. The browser previously
replaced a null tangent rate with zero and could report a zero-tension flight.
Python rejects null for the rate, angle, duration and sample count. The browser
now rejects those same four fields before integration. Only an omitted numeric
option uses its default. A null wrap side still selects the payout direction.

Four rejection tests failed before the fix. Both mirrored default launches
retain the 30 s horizon and 121 samples. Comparing both spin signs, four wrap
selections and all 16 combinations of omitted numeric options against main
gave 128 identical runs. Each of the four fields rejected null and serialized
NaN or either infinity in every run.
