"""Contract tests for the Fleet Agent API conformance runner's install healing."""

from __future__ import annotations

from pathlib import Path

from scripts.run_agent_api_conformance import purge_mixed_opentelemetry_logs


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("", encoding="utf-8")


def test_purge_removes_public_logs_tree_when_legacy_logs_tree_present(
    tmp_path: Path,
) -> None:
    site_packages = tmp_path / "site-packages"
    _touch(site_packages / "opentelemetry" / "_logs" / "_internal" / "__init__.py")
    _touch(site_packages / "opentelemetry" / "logs" / "_internal" / "__init__.py")
    _touch(site_packages / "opentelemetry" / "environment_variables" / "__init__.py")

    removed = purge_mixed_opentelemetry_logs([site_packages])

    assert removed == [site_packages / "opentelemetry" / "logs"]
    assert not (site_packages / "opentelemetry" / "logs").exists()
    assert (site_packages / "opentelemetry" / "_logs").is_dir()
    assert (site_packages / "opentelemetry" / "environment_variables").is_dir()


def test_purge_keeps_consistent_legacy_install(tmp_path: Path) -> None:
    site_packages = tmp_path / "site-packages"
    _touch(site_packages / "opentelemetry" / "_logs" / "_internal" / "__init__.py")
    _touch(site_packages / "opentelemetry" / "environment_variables" / "__init__.py")

    assert purge_mixed_opentelemetry_logs([site_packages]) == []
    assert (site_packages / "opentelemetry" / "_logs").is_dir()


def test_purge_keeps_consistent_public_logs_install(tmp_path: Path) -> None:
    site_packages = tmp_path / "site-packages"
    _touch(site_packages / "opentelemetry" / "logs" / "_internal" / "__init__.py")
    _touch(site_packages / "opentelemetry" / "environment_variables" / "__init__.py")

    assert purge_mixed_opentelemetry_logs([site_packages]) == []
    assert (site_packages / "opentelemetry" / "logs").is_dir()


def test_purge_scans_every_site_packages_root(tmp_path: Path) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"
    _touch(first / "opentelemetry" / "_logs" / "_internal" / "__init__.py")
    _touch(second / "opentelemetry" / "_logs" / "_internal" / "__init__.py")
    _touch(second / "opentelemetry" / "logs" / "_internal" / "__init__.py")

    removed = purge_mixed_opentelemetry_logs([first, tmp_path / "missing", second])

    assert removed == [second / "opentelemetry" / "logs"]
    assert (first / "opentelemetry" / "_logs").is_dir()
