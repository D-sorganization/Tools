---
issue: 6559
summary: "Measure falling-chain gravitational energy changes from node displacements in both RATTLE engines."
branch: "astra-tools-labs/6559-energy-datum"
---

For a free horizontal link with two 1 kg nodes, gravity 4 m/s² and a
1/64 s step, the exact fall is 1/2048 m. At ±2⁴⁴ m that motion rounds
away in the stored coordinates. Both engines now report the resulting
1/2048 normalized energy error. At zero and ±2⁴⁰ m the fall is resolved
and the residual is exactly zero.

The shared U-drop peak measured in Python is 1.2127756895486406e-8.
Recomputing absolute energy at every sample from the stored states using
NumPy long double (63 explicit mantissa bits) gave 1.2127756897432224e-8
at sample 1597. The integration steps and acceptance limits are unchanged.
