"""Failing-first audit suite: subprocess/tempfile/path hygiene DbC guards."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path, PurePosixPath

import pytest

from src.shared.python.ai.adapters.cli_subprocess_runner import (
    managed_temp_file,
    normalize_sandbox_path,
    run_cli_argv,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCAN_ROOTS = (REPO_ROOT / "src" / "shared" / "python", REPO_ROOT / "scripts")
pytestmark = pytest.mark.unit
_BANNED = {
    "os.system",
    "os.popen",
    "subprocess.getoutput",
    "subprocess.getstatusoutput",
    "asyncio.create_subprocess_shell",
}
_SPAWNERS = {
    "subprocess.run",
    "subprocess.Popen",
    "subprocess.call",
    "subprocess.check_call",
    "subprocess.check_output",
}


def _call_name(node: ast.Call) -> str:
    return (
        ast.unparse(node.func)
        if isinstance(node.func, (ast.Name, ast.Attribute))
        else ""
    )


def _kwarg(node: ast.Call, name: str) -> ast.AST | None:
    return next((kw.value for kw in node.keywords if kw.arg == name), None)


def _is_true(node: ast.AST | None) -> bool:
    return isinstance(node, ast.Constant) and node.value is True


def _scan() -> dict[str, list[str]]:
    """One AST walk collecting shell/mktemp/encoding violations.

    The encoding gate is scoped to the Slice A surface (ai/adapters and
    calc_backend/agent_api.py); Slice B extends it repo-wide.
    """
    out: dict[str, list[str]] = {"shell": [], "mktemp": [], "encoding": []}
    for root in SCAN_ROOTS:
        if not root.is_dir():
            continue
        for py_file in sorted(root.rglob("*.py")):
            if "__pycache__" in py_file.parts or "tests" in py_file.parts:
                continue
            rel = py_file.relative_to(REPO_ROOT).as_posix()
            scoped = "ai/adapters" in rel or py_file.name == "agent_api.py"
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)
            for node in ast.walk(tree):
                if not isinstance(node, ast.Call):
                    continue
                name, tag = _call_name(node), f"{rel}:{node.lineno}"
                if name in _BANNED:
                    out["shell"].append(f"{tag} banned {name}")
                if name in {"tempfile.mktemp", "mktemp"}:
                    out["mktemp"].append(f"{tag} mktemp()")
                if name in _SPAWNERS:
                    if _is_true(_kwarg(node, "shell")):
                        out["shell"].append(f"{tag} {name}(shell=True)")
                    if (
                        node.args
                        and isinstance(node.args[0], ast.Constant)
                        and isinstance(node.args[0].value, str)
                    ):
                        out["shell"].append(f"{tag} {name} raw string command")
                if (
                    scoped
                    and name in _SPAWNERS
                    and (
                        _is_true(_kwarg(node, "text"))
                        or _is_true(_kwarg(node, "universal_newlines"))
                    )
                    and _kwarg(node, "encoding") is None
                ):
                    out["encoding"].append(f"{tag} {name}(text=True) no encoding")
    return out


@pytest.fixture(scope="module")
def scan() -> dict[str, list[str]]:
    return _scan()


@pytest.mark.parametrize("key", ["shell", "mktemp", "encoding"])
def test_static_hygiene_gates(scan: dict[str, list[str]], key: str) -> None:
    assert not scan[key], "\n".join(scan[key])


def test_sidekick_cli_bridge_delegates_without_raw_popen() -> None:
    bridge = REPO_ROOT / "src/shared/python/sidekick/agent/cli_bridge.py"
    if not bridge.is_file():
        pytest.skip("cli_bridge.py not present")
    tree = ast.parse(bridge.read_text(encoding="utf-8"), filename=str(bridge))
    raw = [
        _call_name(n)
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and _call_name(n).startswith("subprocess.")
    ]
    assert not raw, f"raw subprocess in cli_bridge: {raw}"


class TestSubprocessAndPathDbCContracts:
    def test_run_cli_argv_rejects_invalid_or_string_argv(self) -> None:
        bad_argvs: list[object] = [
            "echo hello",
            [],
            [""],
            ["   "],
            [sys.executable, "-c", "print(1)\x00"],
            [sys.executable, 123],
        ]
        for bad_argv in bad_argvs:
            with pytest.raises((TypeError, ValueError)):
                run_cli_argv(bad_argv)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "bad_timeout", [0, -1, True, False, float("nan"), float("inf")]
    )
    def test_run_cli_argv_rejects_bad_timeout(self, bad_timeout: object) -> None:
        with pytest.raises((TypeError, ValueError)):
            run_cli_argv([sys.executable, "-c", "pass"], timeout_sec=bad_timeout)  # type: ignore[arg-type]

    def test_run_cli_argv_decodes_utf8_and_invalid_bytes(self) -> None:
        code = (
            "import sys; sys.stdout.buffer.write('CAFÉ — ✓ '.encode('utf-8')"
            " + bytes([255, 254, 10])); sys.stdout.buffer.flush()"
        )
        res = run_cli_argv([sys.executable, "-c", code], timeout_sec=10.0)
        assert res.returncode == 0
        assert "CAFÉ" in res.stdout and "\ufffd" in res.stdout

    def test_run_cli_argv_blocks_windows_batch_metacharacters(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        fake_cmd = tmp_path / "tool.cmd"
        fake_cmd.write_text("@echo off\r\necho %1\r\n", encoding="utf-8")
        monkeypatch.setattr(sys, "platform", "win32")
        with pytest.raises(ValueError, match="metacharacter|cmd|batch|injection"):
            run_cli_argv([str(fake_cmd), "safe & calc.exe"], timeout_sec=5.0)

    def test_managed_temp_file_releases_fd_and_cleans_up(self, tmp_path: Path) -> None:
        with managed_temp_file(
            dir=tmp_path, prefix="audit_", suffix=".json"
        ) as tmp_file:
            assert tmp_file.exists()
            child = (
                "import pathlib, sys; pathlib.Path(sys.argv[1]).write_text("
                "'{\"ok\": true}', encoding='utf-8')"
            )
            proc = subprocess.run(
                [sys.executable, "-c", child, str(tmp_file)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            assert proc.returncode == 0, proc.stderr
            assert tmp_file.read_text(encoding="utf-8") == '{"ok": true}'
        assert not tmp_file.exists()

    @pytest.mark.parametrize(
        "malicious_rel",
        # Pipe-joined malicious inputs (empty first field preserved by leading sep).
        "|.|..|../outside.txt|..\\outside.txt|subdir/../../outside.txt"
        "|subdir\\..\\..\\outside.txt|/etc/passwd|\\Windows\\System32\\drivers\\etc\\hosts"
        "|C:\\Windows\\win.ini|C:relative_drive.txt|bad\x00name.txt|bad<pipe>.txt"
        "|CON|nul.txt|COM1.json".split("|"),
    )
    def test_normalize_sandbox_path_rejects_traversal(
        self, tmp_path: Path, malicious_rel: str
    ) -> None:
        sandbox = tmp_path / "sandbox"
        sandbox.mkdir()
        with pytest.raises(ValueError):
            normalize_sandbox_path(sandbox, malicious_rel)

    def test_normalize_sandbox_path_emits_posix_relative(self, tmp_path: Path) -> None:
        sandbox = tmp_path / "sandbox"
        sandbox.mkdir()
        resolved, rel_posix = normalize_sandbox_path(
            sandbox, r"nested\dir\artifact.json"
        )
        assert rel_posix == "nested/dir/artifact.json"
        assert resolved == sandbox.resolve() / PurePosixPath("nested/dir/artifact.json")
