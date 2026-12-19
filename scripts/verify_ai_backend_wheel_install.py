from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import venv
import zipfile
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_OS_NAMES: frozenset[str] = frozenset({"Linux", "Windows", "Darwin"})
SUPPORTED_ARCHES: frozenset[str] = frozenset({"x86_64", "AMD64", "arm64"})
SUPPORTED_PYTHON_TAGS: tuple[str, ...] = ("cp310", "cp311", "cp312", "cp313")
DEFAULT_REQUIRED_EXPORTS: tuple[str, ...] = ("__version__",)

_FORBIDDEN_RUNNER_RE = re.compile(r"(?i)(?:matlab|^(?:ubuntu|windows|macos)-)")
_WHEEL_FILENAME_RE = re.compile(
    r"^(?P<dist>[^-]+)-(?P<ver>[^-]+)(?:-(?P<build>\d[^-]*))?-(?P<py>[^-]+)-(?P<abi>[^-]+)-(?P<plat>[^-]+)\.whl$"
)

CommandRunner = Callable[..., subprocess.CompletedProcess[str]]


class WheelInstallGateError(RuntimeError):
    """Raised when wheel install qualification fails a contract or probe."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"[{code}] {detail}")
        self.code = code
        self.detail = detail


@dataclass(frozen=True, slots=True)
class HostEnvironment:
    """Host environment specification for native wheel qualification."""

    os_name: str
    arch: str
    python_tag: str
    runner_label: str | None = None


@dataclass(frozen=True, slots=True)
class InstallReceipt:
    """Deterministic qualification receipt emitted by the install gate."""

    schema_version: int
    status: str
    wheel_filename: str
    wheel_sha256: str
    host_os: str
    host_arch: str
    interpreter_tag: str
    compatible_tag: str | None
    import_origin: str | None
    verified_exports: tuple[str, ...]
    blocker_code: str | None
    governance: dict[str, bool]

    def to_json(self) -> str:
        """Serialize receipt to deterministic JSON."""
        payload = {
            "blocker_code": self.blocker_code,
            "compatible_tag": self.compatible_tag,
            "governance": dict(self.governance),
            "host_arch": self.host_arch,
            "host_os": self.host_os,
            "import_origin": self.import_origin,
            "interpreter_tag": self.interpreter_tag,
            "schema_version": self.schema_version,
            "status": self.status,
            "verified_exports": list(self.verified_exports),
            "wheel_filename": self.wheel_filename,
            "wheel_sha256": self.wheel_sha256,
        }
        return json.dumps(payload, sort_keys=True, allow_nan=False, indent=2) + "\n"


def _require(condition: bool, code: str, detail: str) -> None:
    if not condition:
        raise WheelInstallGateError(code, detail)


def _materialize_required_exports(required_exports: object) -> tuple[str, ...]:
    """Materialize required export names, failing closed on non-iterables."""
    if not isinstance(required_exports, Iterable) or isinstance(
        required_exports, (str, bytes)
    ):
        raise WheelInstallGateError(
            "INVALID_REQUIRED_EXPORTS",
            f"required_exports must be an iterable of export names, got {type(required_exports).__name__}",
        )
    names = tuple(required_exports)
    _require(
        len(names) > 0
        and all(isinstance(sym, str) and bool(sym.strip()) for sym in names),
        "INVALID_REQUIRED_EXPORTS",
        "required_exports must contain non-empty export names",
    )
    return tuple(str(sym) for sym in names)


def _validate_preconditions(
    wheel_path: Path,
    host_env: HostEnvironment,
    required_exports: tuple[str, ...],
    timeout_sec: float,
) -> None:
    _require(
        isinstance(wheel_path, Path)
        and wheel_path.is_file()
        and wheel_path.suffix == ".whl",
        "MISSING_WHEEL_FILE",
        f"Wheel file not found: {wheel_path}",
    )
    _require(
        host_env.os_name in SUPPORTED_OS_NAMES
        and host_env.arch in SUPPORTED_ARCHES
        and host_env.python_tag in SUPPORTED_PYTHON_TAGS,
        "INVALID_HOST_ENVIRONMENT",
        f"Unsupported host environment: {host_env}",
    )
    _require(
        not isinstance(timeout_sec, bool)
        and isinstance(timeout_sec, (int, float))
        and not math.isnan(timeout_sec)
        and not math.isinf(timeout_sec)
        and timeout_sec > 0.0,
        "INVALID_TIMEOUT",
        f"Invalid timeout_sec: {timeout_sec!r}",
    )
    _require(
        len(required_exports) > 0
        and all(isinstance(sym, str) and bool(sym.strip()) for sym in required_exports),
        "INVALID_REQUIRED_EXPORTS",
        "required_exports must contain non-empty export names",
    )


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_wheel_metadata_tags(wheel_path: Path) -> list[str]:
    try:
        archive = zipfile.ZipFile(wheel_path, "r")
    except (zipfile.BadZipFile, OSError) as exc:
        raise WheelInstallGateError(
            "CORRUPT_WHEEL", f"Unreadable wheel archive {wheel_path.name}: {exc}"
        ) from exc
    with archive as zf:
        wheel_entries = [
            name for name in zf.namelist() if name.endswith(".dist-info/WHEEL")
        ]
        _require(
            len(wheel_entries) == 1,
            "SPOOFED_WHEEL_TAG",
            "Wheel must contain exactly one .dist-info/WHEEL entry",
        )
        try:
            raw = zf.read(wheel_entries[0]).decode("utf-8", errors="replace")
        except (zipfile.BadZipFile, RuntimeError, NotImplementedError) as exc:
            raise WheelInstallGateError(
                "CORRUPT_WHEEL", f"Unreadable wheel metadata: {exc}"
            ) from exc
    tags = [
        line.split(":", 1)[1].strip()
        for line in raw.splitlines()
        if line.startswith("Tag:")
    ]
    _require(
        len(tags) >= 1, "SPOOFED_WHEEL_TAG", "WHEEL metadata contains no Tag entries"
    )
    return tags


def _wheel_platform_os(plat: str) -> str | None:
    if plat.startswith(("win32", "win_amd64", "win_arm64")):
        return "Windows"
    if plat.startswith("macosx_"):
        return "Darwin"
    if plat.startswith(("manylinux", "musllinux", "linux_")):
        return "Linux"
    return None


def _arch_matches_platform(host_env: HostEnvironment, plat: str) -> bool:
    if host_env.os_name == "Windows":
        return (host_env.arch == "AMD64" and plat == "win_amd64") or (
            host_env.arch == "arm64" and plat == "win_arm64"
        )
    if host_env.os_name == "Linux":
        return (host_env.arch == "x86_64" and plat.endswith("_x86_64")) or (
            host_env.arch == "arm64" and plat.endswith(("_aarch64", "_arm64"))
        )
    if host_env.os_name == "Darwin":
        if plat.endswith("_universal2"):
            return True
        return (host_env.arch == "arm64" and plat.endswith("_arm64")) or (
            host_env.arch == "x86_64" and plat.endswith("_x86_64")
        )
    return False


def _parse_and_verify_wheel_tags(wheel_path: Path, host_env: HostEnvironment) -> str:
    match = _WHEEL_FILENAME_RE.match(wheel_path.name)
    if match is None:
        raise WheelInstallGateError(
            "SPOOFED_WHEEL_TAG", f"Invalid wheel filename: {wheel_path.name}"
        )
    py_tag = match.group("py")
    abi_tag = match.group("abi")
    plat_tag = match.group("plat")
    filename_tag = f"{py_tag}-{abi_tag}-{plat_tag}"

    _require(
        py_tag != "py3" and abi_tag not in {"none", "abi3"} and plat_tag != "any",
        "NON_NATIVE_WHEEL_TAG",
        f"Non-native wheel tag rejected: {filename_tag}",
    )

    meta_tags = _read_wheel_metadata_tags(wheel_path)
    _require(
        filename_tag in meta_tags and set(meta_tags) == {filename_tag},
        "SPOOFED_WHEEL_TAG",
        f"Filename tag {filename_tag} does not match WHEEL metadata tags {meta_tags}",
    )

    _require(
        not ("universal2" in plat_tag and host_env.os_name != "Darwin"),
        "INCOMPATIBLE_PLATFORM_TAG",
        f"universal2 wheel {plat_tag} is incompatible with {host_env.os_name}",
    )

    wheel_os = _wheel_platform_os(plat_tag)
    _require(
        wheel_os == host_env.os_name,
        "CROSS_OS_WHEEL_REJECTED",
        f"Wheel OS {wheel_os} does not match host OS {host_env.os_name}",
    )
    _require(
        py_tag == host_env.python_tag and abi_tag == host_env.python_tag,
        "INTERPRETER_TAG_MISMATCH",
        f"Wheel interpreter/ABI {py_tag}-{abi_tag} does not match {host_env.python_tag}",
    )
    _require(
        _arch_matches_platform(host_env, plat_tag),
        "INCOMPATIBLE_PLATFORM_TAG",
        f"Wheel platform {plat_tag} does not match {host_env.os_name}/{host_env.arch}",
    )
    return filename_tag


def _validate_runner_label(runner_label: str | None) -> str | None:
    if runner_label is None or not runner_label.strip():
        return None
    _require(
        _FORBIDDEN_RUNNER_RE.search(runner_label.strip()) is None,
        "FORBIDDEN_RUNNER_LABEL",
        f"Runner label is forbidden by governance: {runner_label}",
    )
    return runner_label.strip()


def _build_probe_script(required_exports: Sequence[str], venv_dir: Path) -> str:
    exports_json = json.dumps(list(required_exports))
    venv_root_json = json.dumps(str(venv_dir.resolve()))
    return (
        "import json, pathlib, ai_backend\n"
        f"required = {exports_json}\n"
        f"venv_root = pathlib.Path({venv_root_json}).resolve()\n"
        "origin = pathlib.Path(ai_backend.__file__).resolve()\n"
        "in_venv = venv_root in origin.parents and 'site-packages' in origin.parts\n"
        "version = getattr(ai_backend, '__version__', None)\n"
        "verified = []\n"
        "for name in required:\n"
        "    val = getattr(ai_backend, name, None)\n"
        "    if val is not None and (callable(val) or (isinstance(val, str) and bool(val.strip()))):\n"
        "        verified.append(name)\n"
        "print(json.dumps({'import_origin': str(origin), 'version': version, "
        "'verified_exports': sorted(verified), 'in_venv_site_packages': in_venv}))\n"
    )


def _default_runner(
    cmd: Sequence[str], *, env: dict[str, str], timeout: float
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd, env=env, timeout=timeout, capture_output=True, text=True, check=False
    )


def _write_receipt_atomic(receipt_path: Path, receipt: InstallReceipt) -> None:
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = receipt_path.with_name(f"{receipt_path.name}.tmp")
    tmp_path.write_text(receipt.to_json(), encoding="utf-8")
    os.replace(tmp_path, receipt_path)


def _governance_flags() -> dict[str, bool]:
    return {"matlab_runner_repurposed": False, "hosted_runners_enabled": False}


def verify_wheel_install(
    wheel_path: Path,
    *,
    host_env: HostEnvironment,
    required_exports: Iterable[str] = DEFAULT_REQUIRED_EXPORTS,
    runner: CommandRunner | None = None,
    receipt_path: Path | None = None,
    timeout_sec: float = 120.0,
) -> InstallReceipt:
    """Verify a native ai_backend wheel via isolated consumer venv install and import probe."""
    export_names = _materialize_required_exports(required_exports)
    _validate_preconditions(wheel_path, host_env, export_names, timeout_sec)
    compatible_tag = _parse_and_verify_wheel_tags(wheel_path, host_env)
    wheel_sha256 = _sha256_file(wheel_path)

    validated_label = _validate_runner_label(host_env.runner_label)
    if validated_label is None:
        open_receipt = InstallReceipt(
            schema_version=1,
            status="OPEN",
            wheel_filename=wheel_path.name,
            wheel_sha256=wheel_sha256,
            host_os=host_env.os_name,
            host_arch=host_env.arch,
            interpreter_tag=host_env.python_tag,
            compatible_tag=None,
            import_origin=None,
            verified_exports=(),
            blocker_code="MISSING_NATIVE_RUNNER_CAPACITY",
            governance=_governance_flags(),
        )
        if receipt_path is not None:
            _write_receipt_atomic(receipt_path, open_receipt)
        return open_receipt

    exec_runner = runner or _default_runner
    probe_env = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONNOUSERSITE": "1",
        "RUST_ADAPTER_REQUIRE_NATIVE": "1",
    }
    if "SYSTEMROOT" in os.environ:
        probe_env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]

    with tempfile.TemporaryDirectory(prefix="ai_backend_wheel_gate_") as tmp_dir:
        venv_dir = Path(tmp_dir) / "consumer_venv"
        venv.EnvBuilder(with_pip=(runner is None), clear=True).create(venv_dir)
        venv_python = venv_dir / (
            "Scripts/python.exe" if host_env.os_name == "Windows" else "bin/python"
        )

        pip_cmd = [
            str(venv_python),
            "-m",
            "pip",
            "install",
            "--no-index",
            "--no-deps",
            "--no-build-isolation",
            "--force-reinstall",
            str(wheel_path),
        ]
        pip_proc = exec_runner(pip_cmd, env=probe_env, timeout=timeout_sec)
        _require(
            pip_proc.returncode == 0,
            "WHEEL_INSTALL_FAILED",
            f"Offline pip install failed (rc={pip_proc.returncode}): {pip_proc.stderr.strip()}",
        )

        probe_cmd = [
            str(venv_python),
            "-I",
            "-O",
            "-c",
            _build_probe_script(export_names, venv_dir),
        ]
        probe_proc = exec_runner(probe_cmd, env=probe_env, timeout=timeout_sec)
        _require(
            probe_proc.returncode == 0,
            "WHEEL_PROBE_FAILED",
            f"Isolated import probe failed (rc={probe_proc.returncode}): {probe_proc.stderr.strip()}",
        )

    try:
        probe_data = json.loads(probe_proc.stdout)
    except json.JSONDecodeError as exc:
        raise WheelInstallGateError(
            "WHEEL_PROBE_FAILED", f"Invalid JSON from probe: {exc}"
        ) from exc

    import_origin = str(probe_data.get("import_origin", ""))
    in_venv = bool(probe_data.get("in_venv_site_packages", False))
    _require(
        in_venv and "rust_core" not in Path(import_origin).parts,
        "NON_WHEEL_IMPORT_ORIGIN",
        f"ai_backend imported outside isolated wheel site-packages: {import_origin}",
    )

    version = probe_data.get("version")
    verified_exports = tuple(
        sorted(str(item) for item in probe_data.get("verified_exports", []))
    )
    _require(
        isinstance(version, str)
        and bool(version.strip())
        and set(export_names) <= set(verified_exports),
        "MISSING_REQUIRED_EXPORT",
        f"Missing required exports: expected {sorted(export_names)}, got {list(verified_exports)}",
    )

    receipt = InstallReceipt(
        schema_version=1,
        status="QUALIFIED",
        wheel_filename=wheel_path.name,
        wheel_sha256=wheel_sha256,
        host_os=host_env.os_name,
        host_arch=host_env.arch,
        interpreter_tag=host_env.python_tag,
        compatible_tag=compatible_tag,
        import_origin=import_origin,
        verified_exports=verified_exports,
        blocker_code=None,
        governance=_governance_flags(),
    )
    if receipt_path is not None:
        _write_receipt_atomic(receipt_path, receipt)
    return receipt


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify ai_backend wheel install in an isolated consumer venv."
    )
    parser.add_argument(
        "--wheel", type=Path, required=True, help="Path to candidate .whl file."
    )
    parser.add_argument(
        "--host-os", required=True, help="Host OS (Linux, Windows, Darwin)."
    )
    parser.add_argument(
        "--host-arch", required=True, help="Host architecture (x86_64, AMD64, arm64)."
    )
    parser.add_argument(
        "--python-tag", required=True, help="Target Python tag (cp310..cp313)."
    )
    parser.add_argument(
        "--runner-label", default=None, help="Self-hosted runner label."
    )
    parser.add_argument(
        "--require-export",
        action="append",
        dest="required_exports",
        default=None,
        help="Required exported symbol on ai_backend (repeatable).",
    )
    parser.add_argument(
        "--receipt",
        type=Path,
        default=None,
        help="Optional output path for JSON receipt.",
    )
    parser.add_argument(
        "--timeout-sec",
        type=float,
        default=120.0,
        help="Subprocess timeout in seconds.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint returning 0 (QUALIFIED), 1 (failure), or 2 (OPEN capacity)."""
    args = _build_parser().parse_args(argv)
    host_env = HostEnvironment(
        os_name=args.host_os,
        arch=args.host_arch,
        python_tag=args.python_tag,
        runner_label=args.runner_label,
    )
    exports = (
        tuple(args.required_exports)
        if args.required_exports
        else DEFAULT_REQUIRED_EXPORTS
    )
    try:
        receipt = verify_wheel_install(
            args.wheel,
            host_env=host_env,
            required_exports=exports,
            receipt_path=args.receipt,
            timeout_sec=args.timeout_sec,
        )
    except WheelInstallGateError as exc:
        sys.stderr.write(
            json.dumps({"code": exc.code, "detail": exc.detail}, sort_keys=True) + "\n"
        )
        return 1

    sys.stdout.write(receipt.to_json())
    return 2 if receipt.status == "OPEN" else 0


if __name__ == "__main__":
    raise SystemExit(main())
