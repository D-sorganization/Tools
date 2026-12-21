---
issue: 6393
summary: "Pin the seven Screw Axis Lab accuracy corrections one test per correction, classify the tracer trochoids, and state the fixed-screw point path in closed form so the docs claim is arithmetic; the v1 Lab UI stays deferred."
dl_state: "in_review"
next_step: "Land the moving-axis explainer and its web kernel mirror, then verify the Lab at 1280px and 390x844 with screenshots."
owner: "lane tools6393-screw-kernel"
branch: "tools6393-screw-kernel"
paths: "src/rate_of_closure/screw_axis_kernel_ref.py,tests/rate_of_closure/test_screw_axis_accuracy_contract_6393.py,tests/rate_of_closure/test_screw_axis_fixed_screw_path_6393.py,docs/rate_of_closure/screw_axis_analysis.md"
---

Kernel: analyze_body_point_path plus TRACER_RADIUS_FACTORS (0.5d, d, 1.5d, owner-approved 2026-12-20), and fixed_screw_point_path, which returns the point positions of one fixed screw in closed form. Tests: test_screw_axis_accuracy_contract_6393.py, one test per correction with its own tolerance comment, and test_screw_axis_fixed_screw_path_6393.py, which checks the positions against the closed form p(theta) = q + Rot(axis, theta)(p0 - q) + h*theta*axis, the invariant perpendicular radius, the one-pitch-per-radian rise, the helix chord law and the zero-pitch circle. Wording: a fixed screw moves a point on a circle or helix about its axis and never on a rolling-axis trochoid; the trochoid family is a separate prescribed illustration whose axis translates at v_perp under the no-slip relation |v_perp| = omega*d while the body spins, and the zero-pitch circle is stated as the limit of the helix. Review blockers settled on this branch: the twist state is validated in full before any kind is branched on (the at-rest and pure-translation paths used to return ahead of the offset and pitch checks), an offset or pitch the kind cannot carry is refused instead of silently ignored, and the BodyPointPath and analyze_com_twist_checked docstrings state that the path is a modelled illustration rather than the instantaneous centre-of-mass twist. Deferred: Lab UI, alpha=0/90 fixtures and the TS mirror of the tracer classification.
