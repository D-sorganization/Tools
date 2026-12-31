---
issue: 6558
summary: "Locate loaded hand clearance from the first descending root of squared string length in both yoyo engines."
next_step: "Keep the launch-range constraint from PR #6580 open until an admissible domain or new mechanism is specified."
branch: "astra-tools-labs/6558-inbound-clearance"
---

For a taut string let A = I + μa² and C = 2Ea²/A. The no-slip equations give ℓ′² + ℓℓ″ = C. Thus ℓ² is quadratic on each smooth branch. The central impulse reverses ℓ′ and preserves E, so D = (ℓℓ′)² − C(ℓ² − 4a²) is unchanged.

For an inward branch starting at b, the first descending crossing satisfies b² − 4a² = Ct² + 2√D t for elapsed time t. The right side increases throughout the branch. Comparing its square after subtracting Ct² lets both engines bracket the first crossing even if an entire dip below 2a fits inside one step. A double root has no descending crossing.

The clock uses the first representable time at or after the root within the closed horizon. The angular state still comes from the existing integrator. For each engine an independent energy and angular momentum calculation matched 168 event times and 154 trajectories without a crossing, at length scales from 2⁻⁴⁰⁰ to 2⁴⁰⁰. All passed conservation.
