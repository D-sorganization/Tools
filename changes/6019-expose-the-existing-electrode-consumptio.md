---
issue: 6019
summary: "Expose the existing electrode consumption engine over REST/MCP with typed units, bounds, and a worked example."
dl_state: "in_review"
next_step: "Independent review; leave PR unarmed per owner instruction."
branch: "codex/6019-electrode-advancement"
---

Paired UpstreamDrift port for the deferred calc_backend files this change edits (app.py, registry/catalog.py, registry/electrode_catalog.py, registry/wire.py): D-sorganization/UpstreamDrift#16206. The electrode contract and router have no UpstreamDrift counterpart at e16ed5bbcf50d9a2b706d1e98fc5a7d0addab796 and are tools-only ledger rows. UpstreamDrift#14976 is a merged syngas-water port and is not this pair.
