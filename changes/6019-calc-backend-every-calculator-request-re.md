---
issue: 6019
summary: "calc_backend: every calculator request rejects NaN/Infinity through a shared FiniteRequest base (MCP FAILED, REST 422), and REST validation errors stay JSON-safe instead of returning HTTP 500 for non-finite input"
---
