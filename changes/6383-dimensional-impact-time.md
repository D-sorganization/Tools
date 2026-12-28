---
issue: 6383
summary: "Keep representable mixed-scale event-time sensitivities and projection coefficients in the Python and TypeScript impact maps."
next_step: "Require CI and independent review on the submitted head. Preserve the existing transversality threshold and pinned fixtures."
branch: "astra-tools-labs/6383-dimensional-impact-time"
---

For g = (2^1023, 2^-60, 0) and f = (2^-32, 0, 4), g·f = 2^991. The second time-shift component is −2^-1051 and the third-row projection coefficient is −2^-1049. Exchanging g and f transposes the projection. Each engine matched exact rational references for 10,720 time shifts and 4,716 projection matrices, and rejected the same four nontransversal cases.
