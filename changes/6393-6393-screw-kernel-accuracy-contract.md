---
issue: 6393
summary: "Pin the seven Screw Axis Lab accuracy corrections one test per correction and add the tracer trochoid classification to the pure kernel; the v1 Lab UI stays deferred."
dl_state: "in_review"
next_step: "Land the moving-axis explainer and its web kernel mirror, then verify the Lab at 1280px and 390x844 with screenshots."
owner: "lane tools6393-screw-kernel"
branch: "tools6393-screw-kernel"
paths: "src/rate_of_closure/screw_axis_kernel_ref.py,tests/rate_of_closure/test_screw_axis_accuracy_contract_6393.py,docs/rate_of_closure/screw_axis_analysis.md"
---

Kernel: analyze_body_point_path plus TRACER_RADIUS_FACTORS (0.5d, d, 1.5d, owner-approved 2026-12-20). Tests: test_screw_axis_accuracy_contract_6393.py, one test per correction with its own tolerance comment. Deferred: Lab UI, alpha=0/90 fixtures and the TS mirror of the tracer classification.
