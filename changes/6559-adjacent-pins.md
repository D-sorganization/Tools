---
issue: 6559
summary: "Match Python support reactions and zero redundant link tension for adjacent fixed nodes in browser RATTLE."
next_step: "Retain the fixed-link checks in both constraint projections."
branch: "astra-tools-labs/6559-adjacent-pins"
---

A span between anchors must already satisfy the squared-length tolerance. Its zero multiplier follows the canonical Python convention. Active links on either side still undergo both constraint kicks.
