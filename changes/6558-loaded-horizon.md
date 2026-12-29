---
issue: 6558
summary: "Keep loaded yo-yo observation times exact in Python and JavaScript."
next_step: "Keep the loaded launch range decision documented in #6580 separate."
branch: "astra-tools-labs/6558-loaded-horizon"
---

Preserve the supplied SI horizon and reject a positive solver interval lost to scaling. At 51/64 s and 57/64 s both engines previously missed the requested endpoint in opposite directions. Event roots still come from the integrators.
