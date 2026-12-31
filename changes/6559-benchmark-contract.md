---
issue: 6559
summary: "Measure free-fall acceleration against gravity at every sample and pin the shared RATTLE tangency normalization with an exact nonzero launch defect."
next_step: "Retain the three matched Python and browser benchmarks and both independent refinements as the sign-off gates."
branch: "astra-tools-labs/6559-benchmark-contract"
---

The velocity spread among nodes is zero even if all nodes accelerate incorrectly. Both reports now take the maximum of ‖vᵢ(t)/t − (0, −g)‖ across nodes and positive sample times after release from rest. On the shared mesh both engines measured 1.3500311979441904 × 10⁻¹³ m/s², with zero shape drift and zero tension. A temporary common acceleration error of (3, 4) m/s² gives exactly 5 m/s².

The shared record specifies V_c = √max(gL, 2W_in/M) and the peak of |Jᵢv|/(dᵢV_c). A two-metre link with relative speed 2⁻³⁴ m/s along the link and g = 8 m/s² gives V_c = 4 m/s and a normalized defect of 2⁻³⁶. This measures a tolerated launch defect before the first velocity projection.

The canonical sources are in `src/shared/python/falling_chain/` and `src/rate_of_closure/web/src/model/fallingChainRattle.ts`. The path named in the exclusion in #6559 is outside this implementation. Verify the merged PR and these measurements before closing the issue.

| Refinement | Relative change in U-drop impulse vector | Tapered / uniform peak tip speed |
| --- | ---: | ---: |
| Shared mesh and step | baseline | 1.2312616954 |
| Half timestep | 0.000007934% | 1.2312619748 |
| Double mesh | 0.821491082% | 1.2311685302 |

Python and headless Chrome at both widths agree to the digits shown. The largest change in amplification was below 0.00757%. Both refinements passed the 1% limit, all three ratios exceeded unity and the peak normalized energy error remained below 3.266 × 10⁻⁷.
