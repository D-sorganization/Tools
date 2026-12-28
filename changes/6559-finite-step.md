---
issue: 6559
summary: "Reject invalid squared-length tolerances, nonfinite constraint pivots and nonfinite browser RATTLE step outputs."
---

Seven invalid steps returned successfully on main. Keep the squared-length target at 1e-12 times the prescribed length squared. Reject zero or infinite targets before the Newton comparison. Check first and subsequent pivots and validate each returned position, velocity, tension and support impulse. The one-link controls retain exact rest at lengths 2^-450, 1 and 2^450 m and a finite 2^1022 N tension.
