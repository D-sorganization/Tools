"""Stdin JSON bridge between the Tauri desktop shell and the Python engines.

The Tauri shell (``web/src-tauri/src/lib.rs``) runs ``python -m
data_processor.tauri_bridge`` and writes exactly one JSON request to stdin::

    {"command": "compute_plot", "args": {"spec_json": "..."}}

Arguments are parsed as data, never spliced into Python source (Tools #6209).
The result goes to stdout; a rejected request writes stderr and exits 1.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Mapping
from typing import Any, TextIO

__all__ = ["COMMANDS", "MODULE_NAME", "BridgeRequestError", "handle", "main", "run"]

MODULE_NAME = "data_processor.tauri_bridge"

_TREND_TYPES = frozenset({"linear", "polynomial", "exponential", "power"})


class BridgeRequestError(ValueError):
    """Raised when a bridge request violates the request contract."""


def _require_str(args: Mapping[str, Any], key: str) -> str:
    value = args.get(key)
    if not isinstance(value, str):
        raise BridgeRequestError(f"args.{key} must be a string")
    return value


def _compute_plot(args: Mapping[str, Any]) -> str:
    from shared.python.plot_engine.plotly_converter import PlotlyConverter
    from shared.python.plot_engine.specs import PlotSpec

    spec = PlotSpec.model_validate_json(_require_str(args, "spec_json"))
    return json.dumps(PlotlyConverter().convert(spec))


def _compute_trendline(args: Mapping[str, Any]) -> str:
    import numpy as np
    from shared.python.plot_engine.trendline import compute_trendline

    trend_type = _require_str(args, "trend_type")
    if trend_type not in _TREND_TYPES:
        allowed = ", ".join(sorted(_TREND_TYPES))
        raise BridgeRequestError(f"args.trend_type must be one of: {allowed}")
    degree = args.get("degree")
    if degree is None:
        degree = 2
    if not isinstance(degree, int) or isinstance(degree, bool):
        raise BridgeRequestError("args.degree must be an integer or null")
    result = compute_trendline(
        np.asarray(args.get("x"), dtype=np.float64),
        np.asarray(args.get("y"), dtype=np.float64),
        trend_type,
        degree=degree,
    )
    return json.dumps(
        {
            "trend_type": result.trend_type,
            "coefficients": result.coefficients,
            "equation": result.equation,
            "r_squared": result.r_squared,
            "x_pred": result.x_pred.tolist(),
            "y_pred": result.y_pred.tolist(),
        }
    )


def _apply_filter(args: Mapping[str, Any]) -> str:
    import pandas as pd

    from data_processor.core.signal_processor import SignalProcessor
    from data_processor.models import FilterConfig

    data = json.loads(_require_str(args, "data_json"))
    config = json.loads(_require_str(args, "filter_config_json"))
    if not isinstance(config, dict):
        raise BridgeRequestError("args.filter_config_json must encode an object")
    result = SignalProcessor().apply_filter(
        pd.DataFrame(data), FilterConfig.from_mapping(config)
    )
    return str(result.to_json(orient="records", force_ascii=False))


COMMANDS: dict[str, Callable[[Mapping[str, Any]], str]] = {
    "compute_plot": _compute_plot,
    "compute_trendline": _compute_trendline,
    "apply_filter": _apply_filter,
}


def handle(request: object) -> str:
    """Dispatch one decoded request and return its JSON result.

    Raises ``BridgeRequestError`` unless ``request`` is an object whose string
    ``command`` names an entry of :data:`COMMANDS` and whose ``args`` is an object.
    """
    if not isinstance(request, Mapping):
        raise BridgeRequestError("request must be a JSON object")
    command = request.get("command")
    if not isinstance(command, str):
        raise BridgeRequestError("request.command must be a string")
    handler = COMMANDS.get(command)
    if handler is None:
        raise BridgeRequestError(f"Unsupported command: {command!r}")
    args = request.get("args")
    if not isinstance(args, Mapping):
        raise BridgeRequestError("request.args must be a JSON object")
    return handler(args)


def run(stdin: TextIO, stdout: TextIO, stderr: TextIO | None = None) -> int:
    """Read one request from ``stdin``, write the result, return an exit code."""
    err = sys.stderr if stderr is None else stderr
    try:  # JSONDecodeError and pydantic ValidationError are ValueErrors.
        result = handle(json.loads(stdin.read()))
    except (ValueError, TypeError) as exc:
        err.write(f"{type(exc).__name__}: {exc}\n")
        return 1
    stdout.write(result)
    return 0


def main() -> int:
    """Entry point; the Tauri shell sets ``PYTHONIOENCODING=utf-8``."""
    return run(sys.stdin, sys.stdout)


if __name__ == "__main__":
    raise SystemExit(main())
