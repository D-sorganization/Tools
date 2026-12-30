---
issue: 6559
summary: "Preserve signed link loads and support impulses when a short RATTLE step puts the initial velocity defect below the acceptance tolerance."
next_step: "Keep the exact short-step fixture in both engines alongside the U-drop and whip refinement gates."
branch: "astra-tools-labs/6559-support-kick"
---

A 1 kg mass above its anchor and an 8 kg mass below a second anchor under 8 m/s² gravity require −8 N and +64 N of signed link load. Python skipped the projection and returned zero on short steps. The velocity solve now checks the tolerance after projection. Both engines recover the exact loads and the 24 N and 96 N support reactions without changing the panel limits.
