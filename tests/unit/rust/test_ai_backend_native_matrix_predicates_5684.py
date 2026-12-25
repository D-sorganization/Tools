"""Public predicate contract tests for the canonical native matrix gate (#5684)."""

from __future__ import annotations

from typing import Any

import pytest

from scripts.ci.validate_ai_backend_native_matrix import (
    platform_tag_is_supported,
    runner_label_is_native,
)


@pytest.mark.parametrize(
    ("target_os", "plat_tag", "runner_arch", "expected"),
    [
        ("linux", "manylinux_2_17_x86_64", "x86_64", True),
        ("linux", "manylinux_2_39_aarch64", "aarch64", True),
        ("linux", "manylinux_2_5_x86_64", "x86_64", False),
        ("linux", "manylinux1_x86_64", "x86_64", False),
        ("linux", "manylinux_bogus", "x86_64", False),
        ("linux", "linux_x86_64", "x86_64", False),
        ("linux", "win_amd64", "x86_64", False),
        ("linux", "manylinux_2_17_x86_64", "sparc", False),
        ("windows", "win_amd64", "AMD64", True),
        ("windows", "win_arm64", "ARM64", True),
        ("windows", "win_amd64", "ARM64", False),
        ("windows", "manylinux_2_17_x86_64", "AMD64", False),
        ("macos", "macosx_11_0_arm64", "arm64", True),
        ("macos", "macosx_14_0_x86_64", "x86_64", True),
        ("macos", "macosx_10_9_arm64", "arm64", False),
        ("macos", "macosx_14_0_arm64", "x86_64", False),
        ("freebsd", "manylinux_2_17_x86_64", "x86_64", False),
    ],
)
def test_platform_tag_is_supported_matches_gate_policy(
    target_os: str, plat_tag: str, runner_arch: str, expected: bool
) -> None:
    assert platform_tag_is_supported(target_os, plat_tag, runner_arch) is expected


@pytest.mark.parametrize("bad_tag", [None, 1, ["manylinux_2_17_x86_64"]])
def test_platform_tag_is_supported_rejects_non_string_inputs(bad_tag: Any) -> None:
    assert not platform_tag_is_supported("linux", bad_tag, "x86_64")


@pytest.mark.parametrize(
    ("target_os", "label", "expected"),
    [
        ("linux", "fleet-linux-01", True),
        ("windows", "fleet-win-native-01", True),
        ("macos", "fleet-mac-native-01", True),
        ("windows", "windows", False),
        ("linux", "ubuntu", False),
        ("macos", "macos", False),
        ("windows", "windows-latest", False),
        ("linux", "matlab-runner", False),
        ("linux", "d-sorg-fleet", False),
        ("linux", "self-hosted-ubuntu-linux", False),
        ("linux", "fleet-macos-01", False),
        ("freebsd", "fleet-linux-01", False),
    ],
)
def test_runner_label_is_native_matches_gate_policy(
    target_os: str, label: str, expected: bool
) -> None:
    assert runner_label_is_native(target_os, label) is expected


@pytest.mark.parametrize("bad_label", [None, 1, ""])
def test_runner_label_is_native_rejects_non_string_inputs(bad_label: Any) -> None:
    assert not runner_label_is_native("linux", bad_label)


def test_runner_label_is_native_honors_fleet_allowlist() -> None:
    allowed = frozenset({"custom-pool"})
    assert runner_label_is_native("linux", "custom-pool", allowed) is True
    assert runner_label_is_native("linux", "fleet-linux-01", allowed) is False
