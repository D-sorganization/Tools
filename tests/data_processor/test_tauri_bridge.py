"""Tools #6209: Tauri requests reach Python as stdin JSON, never as source."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from data_processor import tauri_bridge

REPO_ROOT = Path(__file__).resolve().parents[2]
LIB_RS = REPO_ROOT / "src/data_processing/data_processor/web/src-tauri/src/lib.rs"
DP_PYTHON = REPO_ROOT / "src/data_processing/data_processor/python"
PYTHONPATH = os.pathsep.join([str(REPO_ROOT / "src"), str(DP_PYTHON)])
# Each payload broke out of (or corrupted) one of the old format! templates.
HOSTILE = [
    "single ' quote",
    'double " quote',
    "back\\slash \\' \\n",
    "new\nline\r\n",
    "unicode é中文 \U0001f3cc",
    "'); __import__('pathlib').Path('{marker}').touch(); ('",
    '", degree=__import__("pathlib").Path("{marker}").touch()) #',
]
LINEAR = {"x": [1], "y": [1], "trend_type": "linear"}
BAD_DEGREE, BAD_X = {**LINEAR, "degree": "2"}, {**LINEAR, "x": "1"}


def _run_bridge(request: object, cwd: Path) -> subprocess.CompletedProcess[str]:
    """Run the bridge exactly the way the Tauri shell does: ``-m`` plus stdin."""
    return subprocess.run(
        [sys.executable, "-m", tauri_bridge.MODULE_NAME],
        input=json.dumps(request),
        capture_output=True,
        text=True,
        encoding="utf-8",
        env={**os.environ, "PYTHONPATH": PYTHONPATH, "PYTHONIOENCODING": "utf-8"},
        cwd=cwd,
        timeout=60,
        check=False,
    )


def _invoke(raw: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = tauri_bridge.run(io.StringIO(raw), out, err)
    return code, out.getvalue(), err.getvalue()


@pytest.mark.parametrize("template", HOSTILE)
def test_hostile_strings_round_trip_without_execution(
    template: str, tmp_path: Path
) -> None:
    marker = tmp_path / "pwned"
    payload = template.replace("{marker}", marker.as_posix())
    series = [{"name": payload, "x": [0.0, 1.0], "y": [1.0, 2.0]}]
    spec_json = json.dumps({"title": payload, "series": series})

    proc = _run_bridge(
        {"command": "compute_plot", "args": {"spec_json": spec_json}}, tmp_path
    )

    assert proc.returncode == 0, proc.stderr
    assert not marker.exists()
    result = json.loads(proc.stdout)
    assert result["layout"]["title"]["text"] == payload
    assert result["data"][0]["name"] == payload


def test_trend_type_is_data_not_code(tmp_path: Path) -> None:
    marker = tmp_path / "pwned"
    hostile = HOSTILE[-1].replace("{marker}", marker.as_posix())
    args = {"x": [0.0, 1.0, 2.0], "y": [0.0, 1.0, 2.0], "trend_type": hostile}

    proc = _run_bridge({"command": "compute_trendline", "args": args}, tmp_path)

    assert proc.returncode == 1
    assert not marker.exists()
    assert "trend_type" in proc.stderr


def test_compute_trendline_returns_fit() -> None:
    args = {**LINEAR, "x": [0, 1, 2, 3], "y": [1, 3, 5, 7], "degree": None}

    code, out, _ = _invoke(json.dumps({"command": "compute_trendline", "args": args}))

    assert code == 0
    result = json.loads(out)
    assert result["trend_type"] == "linear"
    assert result["r_squared"] == pytest.approx(1.0)
    assert len(result["x_pred"]) == len(result["y_pred"])


def test_apply_filter_round_trips_hostile_column_names() -> None:
    column = "sig ' \" \\ \n é"
    args = {
        "data_json": json.dumps([{column: float(i)} for i in range(32)]),
        "filter_config_json": '{"filter_type": "Moving Average", "ma_window": 3}',
    }

    code, out, err = _invoke(json.dumps({"command": "apply_filter", "args": args}))

    assert code == 0, err
    records = json.loads(out)
    assert len(records) == 32
    assert list(records[0]) == [column]


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("not json", "JSONDecodeError"),
        ("[]", "JSON object"),
        ('{"args": {}}', "command"),
        ('{"command": "rm_rf", "args": {}}', "Unsupported command"),
        ('{"command": "compute_plot", "args": []}', "args"),
        ('{"command": "compute_plot", "args": {}}', "spec_json"),
        (json.dumps({"command": "compute_trendline", "args": BAD_DEGREE}), "degree"),
        (json.dumps({"command": "compute_trendline", "args": BAD_X}), "1-D"),
    ],
)
def test_malformed_requests_fail_closed(raw: str, message: str) -> None:
    code, out, err = _invoke(raw)

    assert (code, out) == (1, "")
    assert message in err


def test_tauri_shell_never_builds_python_source() -> None:
    source = LIB_RS.read_text(encoding="utf-8")

    assert '"-c"' not in source
    assert "import json" not in source
    assert "Stdio::piped()" in source
    assert tauri_bridge.MODULE_NAME in source
