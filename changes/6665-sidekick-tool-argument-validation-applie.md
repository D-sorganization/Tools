---
issue: 6665
summary: "Sidekick tool-argument validation applies root-level $ref/anyOf/oneOf/allOf, const and additionalProperties without properties, so valid discriminated unions are accepted and invalid arguments refused. const and enum compare by JSON type at every depth, and patternProperties and additionalProperties schemas are applied to property values."
dl_state: "in_review"
next_step: "Independent exact-head review."
branch: "fix/6665-root-schema-validation"
---
