---
issue: 6471
summary: "fix(humanoid_character_builder): refuse degenerate support polygons (signed-area rtol 1e-12), reject bool/non-real coordinates with TypeError before finiteness, and fall back to raw points on QhullError; keep -1.0 sentinel and public signatures. UD-PAIR: D-sorganization/UpstreamDrift#16997"
branch: "fix/6471-support-polygon-degenerate"
---
