---
issue: 6383
summary: "Align the Plane Tilts target and up axes with the simulated swing for positive and negative forward tilt."
next_step: "Keep the sign conversion at the Simulation display boundary when revising the guide."
branch: "astra-tools-labs/6383-guide-frame"
---

Swing coordinates (x, y, z) become (x, z, -y) in the app. A positive rotation about swing y therefore rotates about app negative z. Only the displayed forward angle changes sign. The engine, axis-guide oracle and v1 share links retain their conventions. Before and after screenshots are in docs/development/receipts/6383-guide-frame.
