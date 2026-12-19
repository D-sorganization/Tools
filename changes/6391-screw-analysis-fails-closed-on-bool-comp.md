---
issue: 6391
summary: "Screw-analysis fails closed on bool/complex/string/byte-buffer/cyclic/huge-int inputs and float64 overflow (including joint motion), rejects forged MotionKind records, and verify_screw_motion recomputes claimed records with want-scaled scalar tolerance so forged records are rejected (slice 2934)"
---
