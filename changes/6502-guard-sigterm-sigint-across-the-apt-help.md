---
issue: 6502
summary: "Guard SIGTERM/SIGINT across the apt helper spawn so a signal racing Popen is queued until the child group is bound"
title: "Guard Signals Across the Bounded-Command Spawn"
branch: "e2e/tools-6502"
---
