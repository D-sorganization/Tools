"""JSON launch defaults and Python/browser validation parity for Tools #6558."""

from __future__ import annotations

import json

import pytest

from src.astronaut_yoyo.yoyo_lab_model import YoyoLabError

from .test_yoyo_lab_6558_web import CORE, _js, _node, _params, _py

_NUMERIC_OPTIONS = (
    "initial_angular_rate_radps",
    "initial_angle_rad",
    "max_duration_s",
    "samples_per_segment",
)


@pytest.mark.parametrize("field", _NUMERIC_OPTIONS)
def test_explicit_null_is_not_a_numeric_default(field: str) -> None:
    """A nonfinite value serialized as null must not become a valid launch."""
    params = _params(**{field: None})
    with pytest.raises(YoyoLabError, match=field):
        _py(params)
    script = f"""
const lab = require({json.dumps(str(CORE))});
try {{
  lab.simulateAxle({json.dumps(params)});
  console.log(false);
}} catch (error) {{
  const field = {json.dumps(field)};
  console.log(error instanceof RangeError && error.message.includes(field));
}}
"""
    assert _node(script) is True


@pytest.mark.parametrize("sign", [-1, 1])
def test_omitted_options_preserve_neutral_payout(sign: int) -> None:
    """Null wrap side still selects payout, with zero angle and zero rate."""
    params = _params(initial_spin_radps=sign / 8, axle_radius_m=1 / 32)
    for field in _NUMERIC_OPTIONS:
        del params[field]
    reference = _py(params)
    browser = _js(params)
    assert browser["time_s"][-1] == reference.time_s[-1] == 30
    assert len(browser["time_s"]) == len(reference.time_s) == 121
    assert browser["wrap_side"][0] == reference.wrap_side[0] == -sign
    assert browser["angle_rad"][0] == reference.angle_rad[0] == 0
    assert browser["tension_n"] == reference.tension_n.tolist() == [0] * 121
