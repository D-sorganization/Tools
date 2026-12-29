---
issue: 6558
summary: "Reject nonfinite COM angular momentum and unusable angular scales in both axle engines."
next_step: "The loaded launch domain decision in #6580 remains open."
branch: "astra-tools-labs/6558-angular-diagnostics"
---

Immediate hand clearance isolates angular momentum from solver error. The last finite power-of-two scale passes exactly. Neither engine can certify a run with an infinite angular scale or publish an infinite COM angular momentum.
