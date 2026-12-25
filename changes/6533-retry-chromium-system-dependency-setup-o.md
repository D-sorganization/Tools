---
issue: 6533
summary: "Retry Chromium system dependency setup once on transient network errors in CI Standard."
next_step: "Verify both src-rest shards in CI and the next main run."
branch: "astra-tools-labs/6533-chromium-deps"
---

The dependency installer releases the apt lock before waiting. Persistent failures stop the job before browser installation.
