---
issue: 6003
summary: "Movement optimizer state files now round-trip n_joint_limit_violations and fail closed when success contradicts the solver status, and syngas water curve rows carry unit-tagged columns"
next_step: "independent exact-head review, then arm via safe_arm_pr.py"
branch: "muse-ember-1/6003-unit-convergence"
paths: "src/movement_optimizer/persistence.py,src/shared/python/sidekick/process_calculators/syngas_water_calculator.py,src/movement_optimizer/tests/test_issue_6003_persistence_convergence.py,tests/shared/python/process_calculators/test_syngas_water_curve_units_6003.py,tests/shared/python/process_calculators/test_syngas_water_calculator_edge_cases.py"
---
