"""Fail-closed finite-input guards for :mod:`signal_toolkit.limits` (#6206).

Every public limiter must reject NaN/Inf parameters (and NaN/Inf signal
samples) with a ``ValueError`` instead of silently emitting NaN, ignoring
the limit, or leaking an ``OverflowError`` from ``int(inf)``.
"""

from __future__ import annotations

import numpy as np
import pytest
from signal_toolkit.core import Signal
from signal_toolkit.limits import (
    SaturationMode,
    _apply_saturation_values,
    apply_backlash,
    apply_deadband,
    apply_hysteresis,
    apply_rate_limiter,
    apply_saturation,
    create_saturation_function,
)

NON_FINITE = [float("nan"), float("inf"), float("-inf")]


@pytest.fixture
def ramp_signal() -> Signal:
    return Signal(
        time=np.linspace(0.0, 1.0, 21),
        values=np.linspace(-2.0, 2.0, 21),
        name="ramp",
    )


@pytest.fixture
def nan_signal() -> Signal:
    values = np.linspace(-2.0, 2.0, 21)
    values[5] = float("nan")
    return Signal(time=np.linspace(0.0, 1.0, 21), values=values, name="nan")


class TestSaturationGuards:
    @pytest.mark.parametrize("bad", NON_FINITE)
    @pytest.mark.parametrize("bound", ["lower", "upper"])
    def test_rejects_non_finite_bounds(
        self, ramp_signal: Signal, bound: str, bad: float
    ) -> None:
        with pytest.raises(ValueError, match=f"{bound} must be finite"):
            apply_saturation(ramp_signal, **{bound: bad})

    def test_rejects_nan_signal_values(self, nan_signal: Signal) -> None:
        with pytest.raises(ValueError, match="finite values"):
            apply_saturation(nan_signal)

    @pytest.mark.parametrize("bad", [0.0, -1.0])
    def test_rejects_non_positive_smoothness(
        self, ramp_signal: Signal, bad: float
    ) -> None:
        with pytest.raises(ValueError, match="smoothness must be positive"):
            apply_saturation(ramp_signal, mode=SaturationMode.TANH, smoothness=bad)

    def test_rejects_non_finite_smoothness(self, ramp_signal: Signal) -> None:
        with pytest.raises(ValueError, match="smoothness must be finite"):
            apply_saturation(
                ramp_signal, mode=SaturationMode.TANH, smoothness=float("inf")
            )

    def test_hard_mode_ignores_smoothness(self, ramp_signal: Signal) -> None:
        """HARD clipping does not use smoothness; zero stays accepted."""
        result = apply_saturation(ramp_signal, mode=SaturationMode.HARD, smoothness=0.0)
        assert np.all(np.isfinite(result.values))

    def test_values_helper_rejects_non_finite_array(self) -> None:
        with pytest.raises(ValueError, match="finite values"):
            _apply_saturation_values(
                np.array([0.0, np.nan]), -1.0, 1.0, SaturationMode.HARD, 1.0
            )


class TestRateLimiterGuards:
    @pytest.mark.parametrize("bad", NON_FINITE)
    def test_rejects_non_finite_max_rate(self, ramp_signal: Signal, bad: float) -> None:
        with pytest.raises(ValueError, match="max_rate must be finite"):
            apply_rate_limiter(ramp_signal, max_rate=bad)

    @pytest.mark.parametrize("bad", [0.0, -0.01])
    def test_rejects_non_positive_transition_time(
        self, ramp_signal: Signal, bad: float
    ) -> None:
        with pytest.raises(ValueError, match="transition_time must be positive"):
            apply_rate_limiter(
                ramp_signal,
                max_rate=1.0,
                smooth_transition=True,
                transition_time=bad,
            )

    def test_rejects_nan_signal_values(self, nan_signal: Signal) -> None:
        with pytest.raises(ValueError, match="finite values"):
            apply_rate_limiter(nan_signal, max_rate=1.0)

    def test_rejects_non_finite_time_step(self) -> None:
        signal = Signal(
            time=np.array([0.0, np.nan, 2.0]),
            values=np.array([0.0, 1.0, 2.0]),
            name="bad-time",
        )
        with pytest.raises(ValueError, match="signal.dt must be finite"):
            apply_rate_limiter(signal, max_rate=1.0)

    def test_rejects_non_positive_time_step(self) -> None:
        signal = Signal(
            time=np.array([2.0, 1.0, 0.0]),
            values=np.array([0.0, 1.0, 2.0]),
            name="reversed-time",
        )
        with pytest.raises(ValueError, match="signal.dt must be positive"):
            apply_rate_limiter(signal, max_rate=1.0)


class TestDeadbandGuards:
    @pytest.mark.parametrize("bad", NON_FINITE)
    def test_rejects_non_finite_threshold(
        self, ramp_signal: Signal, bad: float
    ) -> None:
        with pytest.raises(ValueError, match="threshold must be finite"):
            apply_deadband(ramp_signal, threshold=bad)

    @pytest.mark.parametrize("bad", NON_FINITE)
    def test_rejects_non_finite_center(self, ramp_signal: Signal, bad: float) -> None:
        with pytest.raises(ValueError, match="center must be finite"):
            apply_deadband(ramp_signal, threshold=0.5, center=bad)

    def test_rejects_non_finite_smoothness(self, ramp_signal: Signal) -> None:
        with pytest.raises(ValueError, match="smoothness must be finite"):
            apply_deadband(
                ramp_signal, threshold=0.5, smooth=True, smoothness=float("nan")
            )

    @pytest.mark.parametrize("bad", [0.0, -1.0])
    def test_rejects_non_positive_smoothness(
        self, ramp_signal: Signal, bad: float
    ) -> None:
        with pytest.raises(ValueError, match="smoothness must be positive"):
            apply_deadband(ramp_signal, threshold=0.5, smooth=True, smoothness=bad)

    def test_rejects_nan_signal_values(self, nan_signal: Signal) -> None:
        with pytest.raises(ValueError, match="finite values"):
            apply_deadband(nan_signal, threshold=0.5)


class TestHysteresisGuards:
    @pytest.mark.parametrize("bad", NON_FINITE)
    @pytest.mark.parametrize("bound", ["threshold_up", "threshold_down"])
    def test_rejects_non_finite_thresholds(
        self, ramp_signal: Signal, bound: str, bad: float
    ) -> None:
        kwargs = {"threshold_up": 0.5, "threshold_down": -0.5, bound: bad}
        with pytest.raises(ValueError, match=f"{bound} must be finite"):
            apply_hysteresis(ramp_signal, **kwargs)

    def test_rejects_inverted_thresholds(self, ramp_signal: Signal) -> None:
        with pytest.raises(ValueError, match="threshold_down"):
            apply_hysteresis(ramp_signal, threshold_up=-0.5, threshold_down=0.5)

    def test_rejects_non_finite_smoothness(self, ramp_signal: Signal) -> None:
        with pytest.raises(ValueError, match="smoothness must be finite"):
            apply_hysteresis(
                ramp_signal,
                threshold_up=0.5,
                threshold_down=-0.5,
                smooth=True,
                smoothness=float("inf"),
            )

    def test_rejects_nan_signal_values(self, nan_signal: Signal) -> None:
        with pytest.raises(ValueError, match="finite values"):
            apply_hysteresis(nan_signal, threshold_up=0.5, threshold_down=-0.5)

    @pytest.mark.parametrize("bad", NON_FINITE)
    @pytest.mark.parametrize("output", ["output_high", "output_low"])
    def test_rejects_non_finite_outputs(self, output: str, bad: float) -> None:
        signal = Signal(
            time=np.linspace(0.0, 1.0, 21),
            values=np.linspace(-2.0, 2.0, 21),
            name="ramp",
        )
        kwargs = {"output_high": 1.0, "output_low": 0.0, output: bad}
        with pytest.raises(ValueError, match=f"{output} must be finite"):
            apply_hysteresis(signal, threshold_up=0.5, threshold_down=-0.5, **kwargs)


class TestBacklashGuards:
    @pytest.mark.parametrize("bad", NON_FINITE)
    def test_rejects_non_finite_width(self, ramp_signal: Signal, bad: float) -> None:
        with pytest.raises(ValueError, match="backlash_width must be finite"):
            apply_backlash(ramp_signal, backlash_width=bad)

    @pytest.mark.parametrize("bad", NON_FINITE)
    def test_rejects_non_finite_smoothness(
        self, ramp_signal: Signal, bad: float
    ) -> None:
        with pytest.raises(ValueError, match="smoothness must be finite"):
            apply_backlash(ramp_signal, backlash_width=0.5, smoothness=bad)

    def test_rejects_nan_signal_values(self, nan_signal: Signal) -> None:
        with pytest.raises(ValueError, match="finite values"):
            apply_backlash(nan_signal, backlash_width=0.5)


class TestSaturationFactoryGuards:
    @pytest.mark.parametrize("bad", NON_FINITE)
    @pytest.mark.parametrize("bound", ["lower", "upper"])
    def test_rejects_non_finite_bounds(self, bound: str, bad: float) -> None:
        kwargs = {"lower": -1.0, "upper": 1.0, bound: bad}
        with pytest.raises(ValueError, match=f"{bound} must be finite"):
            create_saturation_function(**kwargs)

    def test_rejects_inverted_bounds_eagerly(self) -> None:
        with pytest.raises(ValueError, match="cannot be greater than upper"):
            create_saturation_function(lower=1.0, upper=-1.0)
