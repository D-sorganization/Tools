"""Tests for the Node-free WSCG ci_metrics raw-array recompute verifier (#6388)."""

from __future__ import annotations

import ast
import copy
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from scripts.wscg.verify_wscg_caption_and_camera_presets import WscgVerificationError
from scripts.wscg.verify_wscg_ci_metrics import (
    DEFAULT_SETTINGS_PATH,
    METRIC_KEYS,
    canonical_json,
    js_number_string,
    load_ci_metrics_settings,
    main,
    recompute_ci_metrics,
    verify_ci_metrics,
    verify_fixture_file,
    verify_payload_digest,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_PATH = (
    REPO_ROOT / "tests" / "fixtures" / "wscg_explorer" / "a1_141_reference.v1.json"
)
MODULE_PATH = REPO_ROOT / "scripts" / "wscg" / "verify_wscg_ci_metrics.py"


@pytest.fixture()
def document() -> dict[str, Any]:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


@pytest.fixture()
def settings():
    return load_ci_metrics_settings()


def _write(tmp_path: Path, payload: object, name: str) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_committed_fixture_recomputes_to_its_declared_metrics(
    document, settings
) -> None:
    recomputed = verify_ci_metrics(document["fixture"], settings)
    assert set(recomputed) == set(METRIC_KEYS)
    for key in METRIC_KEYS:
        assert recomputed[key] == document["fixture"]["ci_metrics"][key], key


def test_committed_fixture_digest_and_file_verify(document, settings) -> None:
    assert verify_payload_digest(document) == document["manifest"]["payload_sha256"]
    assert verify_fixture_file(FIXTURE_PATH, settings) == recompute_ci_metrics(
        document["fixture"], settings
    )


@pytest.mark.parametrize("key", METRIC_KEYS)
def test_declared_metric_that_disagrees_with_frames_is_rejected(
    document, settings, key
) -> None:
    fixture = document["fixture"]
    nudge = 10 * settings.agreement_tol[key] + abs(fixture["ci_metrics"][key]) * 1e-6
    fixture["ci_metrics"][key] += nudge
    with pytest.raises(WscgVerificationError, match=f"ci_metrics.{key}"):
        verify_ci_metrics(fixture, settings)


def test_missing_declared_metric_is_rejected(document, settings) -> None:
    del document["fixture"]["ci_metrics"]["targetward_dot"]
    with pytest.raises(WscgVerificationError, match="ci_metrics.targetward_dot"):
        verify_ci_metrics(document["fixture"], settings)


def test_recomputed_metric_outside_its_pin_is_rejected_even_if_declared_matches(
    document, settings
) -> None:
    fixture = document["fixture"]
    scale = 1 + 10 * settings.pins["det_r_max_err"]
    fixture["frames"][5]["rotation_matrix"][0] = [
        c * scale for c in fixture["frames"][5]["rotation_matrix"][0]
    ]
    fixture["ci_metrics"].update(recompute_ci_metrics(fixture, settings))
    with pytest.raises(WscgVerificationError, match="det_r_max_err"):
        verify_ci_metrics(fixture, settings)


def test_rms_velocity_outside_pin_band_is_rejected(document, settings) -> None:
    fixture = document["fixture"]
    fixture["velocity_m_s"] = [v * 2 for v in fixture["velocity_m_s"]]
    fixture["ci_metrics"].update(recompute_ci_metrics(fixture, settings))
    with pytest.raises(WscgVerificationError, match="rms_velocity_m_s"):
        verify_ci_metrics(fixture, settings)


def test_non_positive_targetward_dot_is_rejected(document, settings) -> None:
    fixture = document["fixture"]
    fixture["targetward_e_hat"] = [-c for c in fixture["targetward_e_hat"]]
    fixture["ci_metrics"].update(recompute_ci_metrics(fixture, settings))
    with pytest.raises(WscgVerificationError, match="targetward_dot"):
        verify_ci_metrics(fixture, settings)


@pytest.mark.parametrize(
    ("mutate", "match"),
    [
        (lambda fx: fx["frames"].pop(), "frames"),
        (lambda fx: fx["velocity_m_s"].pop(), "velocity_m_s"),
        (lambda fx: fx.__setitem__("target_frame_index", 10_000), "target_frame_index"),
        (
            lambda fx: fx["frames"][3].__setitem__("base", [1.0, 2.0]),
            r"frames\[3\].base",
        ),
        (
            lambda fx: fx["frames"][4]["rotation_matrix"][1].__setitem__(
                0, float("nan")
            ),
            r"frames\[4\].rotation_matrix",
        ),
        (lambda fx: fx["frames"][2]["ztcf"].__setitem__(1, True), r"frames\[2\].ztcf"),
        (lambda fx: fx.__setitem__("target_frame_index", True), "target_frame_index"),
        (
            lambda fx: fx["targetward_e_hat"].__setitem__(0, float("inf")),
            "targetward_e_hat",
        ),
        (
            lambda fx: fx["targetward_e_hat"].__setitem__(1, "x"),
            "targetward_e_hat",
        ),
    ],
    ids=[
        "short-frames",
        "short-velocity",
        "target-range",
        "base-len",
        "nan",
        "bool",
        "bool-target",
        "inf-e-hat",
        "str-e-hat",
    ],
)
def test_malformed_raw_arrays_are_rejected(document, settings, mutate, match) -> None:
    mutate(document["fixture"])
    with pytest.raises(WscgVerificationError, match=match):
        recompute_ci_metrics(document["fixture"], settings)


def test_payload_digest_mismatch_is_rejected(document) -> None:
    document["fixture"]["velocity_m_s"][0] += 1e-9
    with pytest.raises(WscgVerificationError, match="SHA-256"):
        verify_payload_digest(document)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0.0, "0"),
        (-0.0, "0"),
        (1.0, "1"),
        (-2.5, "-2.5"),
        (0.01, "0.01"),
        (1e-05, "0.00001"),
        (1.5e-06, "0.0000015"),
        (1e-07, "1e-7"),
        (2.220446049250313e-16, "2.220446049250313e-16"),
        (123456789012345680000.0, "123456789012345680000"),
        (1e21, "1e+21"),
        (1.5e300, "1.5e+300"),
    ],
)
def test_js_number_string_matches_ecmascript(value, expected) -> None:
    assert js_number_string(value) == expected


def test_canonical_json_sorts_keys_and_rejects_non_finite() -> None:
    assert (
        canonical_json({"b": [1, 0.5, None, True], "a": "x"})
        == '{"a":"x","b":[1,0.5,null,true]}'
    )
    with pytest.raises(WscgVerificationError, match="non-finite"):
        canonical_json({"a": math.inf})
    with pytest.raises(WscgVerificationError, match="unsupported"):
        canonical_json({"a": (1, 2)})


def test_settings_cover_every_metric_with_positive_tolerances(settings) -> None:
    assert set(settings.agreement_tol) == set(METRIC_KEYS)
    assert all(tol > 0 for tol in settings.agreement_tol.values())
    assert settings.frame_count > 0


@pytest.mark.parametrize(
    "mutate",
    [
        lambda s: s.pop("frame_count"),
        lambda s: s.__setitem__("frame_count", 0),
        lambda s: s["agreement_tol"].pop("delta_max"),
        lambda s: s["agreement_tol"].__setitem__("rms_velocity_m_s", -1.0),
        lambda s: s["pins"].__setitem__("delta_max", "big"),
        lambda s: s["pins"].pop("rms_velocity_tol"),
    ],
    ids=[
        "no-frame-count",
        "zero-frame-count",
        "missing-tol",
        "negative-tol",
        "str-pin",
        "no-pin",
    ],
)
def test_malformed_settings_are_rejected(tmp_path, mutate) -> None:
    raw = json.loads(DEFAULT_SETTINGS_PATH.read_text(encoding="utf-8"))
    mutate(raw)
    with pytest.raises(WscgVerificationError):
        load_ci_metrics_settings(_write(tmp_path, raw, "settings.json"))


def test_cli_exit_codes(document, tmp_path) -> None:
    assert main([str(FIXTURE_PATH)]) == 0
    tampered = copy.deepcopy(document)
    tampered["fixture"]["ci_metrics"]["delta_max"] = 0.0
    assert main([str(_write(tmp_path, tampered, "tampered.json"))]) == 1


def test_cli_still_fails_closed_under_python_optimize(document, tmp_path) -> None:
    tampered = copy.deepcopy(document)
    tampered["fixture"]["ci_metrics"]["orthogonality_max_err"] = 0.5
    path = _write(tmp_path, tampered, "tampered.json")
    code = (
        "import sys; from scripts.wscg.verify_wscg_ci_metrics import main; "
        "sys.exit(main(sys.argv[1:]))"
    )
    result = subprocess.run(
        [sys.executable, "-O", "-c", code, str(path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 1, result.stderr


def test_module_has_no_bare_assert() -> None:
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    assert not [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]


def test_huge_finite_velocities_recompute_to_finite_rms(document, settings) -> None:
    """`v*v` overflows for 1e200; the RMS must stay finite (hypot-scaled)."""
    fixture = document["fixture"]
    fixture["velocity_m_s"] = [1e200] * len(fixture["velocity_m_s"])
    recomputed = recompute_ci_metrics(fixture, settings)
    assert math.isfinite(recomputed["rms_velocity_m_s"])
    assert recomputed["rms_velocity_m_s"] == pytest.approx(1e200, rel=1e-12)


def test_forged_huge_velocity_record_fails_pin_on_recompute(document, settings) -> None:
    """Forged record: declared metrics match the (finite) recompute, pin rejects."""
    fixture = document["fixture"]
    fixture["velocity_m_s"] = [1e200] * len(fixture["velocity_m_s"])
    fixture["ci_metrics"].update(recompute_ci_metrics(fixture, settings))
    with pytest.raises(WscgVerificationError, match="rms_velocity_m_s"):
        verify_ci_metrics(fixture, settings)


def test_overflowing_determinant_fails_closed_not_silently_zero(
    document, settings
) -> None:
    """inf-inf determinant (NaN) must raise, not be dropped by max()."""
    fixture = document["fixture"]
    fixture["frames"][5]["rotation_matrix"] = [
        [1e200, 1e200, 0.0],
        [1e200, 1e200, 0.0],
        [0.0, 0.0, 1.0],
    ]
    with pytest.raises(WscgVerificationError, match=r"det_r_max_err.*non-finite"):
        recompute_ci_metrics(fixture, settings)


@pytest.mark.parametrize(
    ("row", "e_hat"),
    [
        ([0.8, 0.6, 0.0], [1.5e308, 1.5e308, 0.0]),
        ([2.0, 2.0, 0.0], [1e308, -1e308, 0.0]),
    ],
    ids=["overflow-inf", "cancellation-nan"],
)
def test_overflowing_targetward_dot_fails_closed(
    document, settings, row, e_hat
) -> None:
    """Finite inputs overflowing the dot must raise targetward_dot non-finite.

    The rotation stays finite (det/orthogonality finite) so the failure is
    reached at targetward_dot, unlike a huge row which fails earlier.
    """
    fixture = document["fixture"]
    target = fixture["target_frame_index"]
    fixture["frames"][target]["rotation_matrix"] = [
        row,
        [-0.6, 0.8, 0.0] if row[0] == 0.8 else [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ]
    fixture["targetward_e_hat"] = e_hat
    with pytest.raises(WscgVerificationError, match=r"targetward_dot.*non-finite"):
        recompute_ci_metrics(fixture, settings)


def test_overflowing_delta_fails_closed(document, settings) -> None:
    """abs(1e308 - -1e308) is inf from finite inputs; delta must raise."""
    fixture = document["fixture"]
    fixture["frames"][5]["base"] = [1e308, 0.0, 0.0]
    fixture["frames"][5]["ztcf"] = [-1e308, 0.0, 0.0]
    with pytest.raises(WscgVerificationError, match=r"delta_max.*non-finite"):
        recompute_ci_metrics(fixture, settings)
