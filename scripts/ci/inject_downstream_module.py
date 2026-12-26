"""Inject and verify real sibling-repo modules in a cross-repo test workspace.

Refs Tools #6539. The ``Cross-Repo Python Integration`` job injects the Tools
source tree into a downstream checkout, and the downstream's own ``src``
precedes Tools on ``sys.path`` during consumer tests. Python binds a module
name to the first file that path order offers, so an empty placeholder left by
preparation shadows the real module and every consumer import of it fails with
``ImportError`` -- silently, and only deep inside collection.

This module is the single mechanism the lane may use: it links the real file
where the host allows symlinks and otherwise makes a verified copy, always
materialising into a temporary name that is renamed only after its digest is
compared with the source, so no failure path can leave an empty placeholder.
``verify`` recomputes that resolution instead of trusting the preparation step,
because a later step (or a reverted ``touch``) can re-shadow the module after
injection succeeded. Exit codes: 0 verified, 1 finding, 2 contract error.
Branches are explicit ``_reject`` raises rather than ``assert`` because the
gate runs under ``python -O``, where assertions disappear.

Refs Tools #6557. A downstream that packages its pinned Tools snapshot rejects a
dirty pin *while* generating editable metadata, so the candidate may only reach
the pinned tree after that install, and ``verify`` alone is not proof: it
compares files, while ``prove`` asks a child interpreter which file the module
actually binds, so a stale pin or a published wheel cannot pass as the candidate.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import NoReturn

LINKED = "linked"
COPIED = "copied"
PRESERVED = "preserved"

MISSING_SOURCE = "MISSING_SOURCE"
EMPTY_SOURCE = "EMPTY_SOURCE"
SOURCE_UNPARSEABLE = "SOURCE_UNPARSEABLE"
SOURCE_MISSING_NAME = "SOURCE_MISSING_NAME"
PARENT_MISSING = "PARENT_MISSING"
MECHANISM_FAILED = "INJECTION_MECHANISM_FAILED"
CONTENT_MISMATCH = "INJECTED_CONTENT_MISMATCH"
MODULE_NOT_FOUND = "MODULE_NOT_FOUND"
SHADOW_EMPTY = "SHADOW_MODULE_EMPTY"
SHADOW_MISSING_NAME = "SHADOW_MISSING_NAME"
SHADOW_UNPARSEABLE = "SHADOW_MODULE_UNPARSEABLE"
SHADOW_CONTENT_MISMATCH = "SHADOW_CONTENT_MISMATCH"
SHADOW_WRONG_TARGET = "SHADOW_WRONG_TARGET"
SHADOW_DANGLING = "SHADOW_DANGLING_LINK"

IMPORT_FAILED = "CANDIDATE_IMPORT_FAILED"
NO_MODULE_ORIGIN = "CANDIDATE_NO_ORIGIN"
ORIGIN_OUTSIDE_ROOT = "CANDIDATE_ORIGIN_OUTSIDE_ROOT"
STALE_MODULE_RESOLVED = "CANDIDATE_STALE_MODULE"
PROVEN_MISSING_NAME = "CANDIDATE_MISSING_NAME"

_STAGE_MARK = ".inject-tmp"
_READ_CHUNK = 1 << 20


class InjectionError(RuntimeError):
    """Raised when an injection cannot be proven safe to perform."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"[{code}] {detail}")
        self.code = code
        self.detail = detail


@dataclass(frozen=True, slots=True)
class InjectionRecord:
    """One destination and the digest it was proven to carry."""

    destination: str
    mode: str
    source_sha256: str
    destination_sha256: str


@dataclass(frozen=True, slots=True)
class ResolutionRecord:
    """The module Python would actually bind, plus what it defines."""

    resolved_path: str
    source_sha256: str
    resolved_sha256: str
    matches_source: bool
    defines: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ProvenRecord:
    """The file a child interpreter actually bound for a module name."""

    origin: str
    candidate_sha256: str
    origin_sha256: str
    matches_candidate: bool
    defines: tuple[str, ...]


def _reject(code: str, detail: str) -> NoReturn:
    raise InjectionError(code, detail)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(_READ_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def _defined_names(path: Path, failure_code: str) -> set[str]:
    """Return every name the module binds at import time."""
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (SyntaxError, ValueError, UnicodeDecodeError) as exc:
        _reject(failure_code, f"{path} cannot be parsed: {exc}")
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names.update(part for target in targets for part in _target_names(target))
        elif isinstance(node, ast.Import):
            names.update(
                alias.asname or alias.name.split(".")[0] for alias in node.names
            )
        elif isinstance(node, ast.ImportFrom):
            names.update(alias.asname or alias.name for alias in node.names)
    return names


def _target_names(target: ast.expr) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        return [name for element in target.elts for name in _target_names(element)]
    return []


def _inspect_source(source: Path, requires: Sequence[str]) -> tuple[str, set[str]]:
    if not source.is_file():
        _reject(MISSING_SOURCE, f"{source} is not an existing regular file")
    if source.stat().st_size == 0:
        detail = f"{source} is empty; injecting it would shadow the contract"
        _reject(EMPTY_SOURCE, detail)
    names = _defined_names(source, SOURCE_UNPARSEABLE)
    missing = sorted(set(requires) - names)
    if missing:
        _reject(SOURCE_MISSING_NAME, f"{source} does not define {missing}")
    return _sha256(source), names


def _stage(source: Path, staged: Path) -> str:
    """Materialise ``source`` at ``staged`` by link, else by verified copy."""
    try:
        os.symlink(source, staged)
        return LINKED
    except OSError:
        pass
    try:
        shutil.copyfile(source, staged)
        return COPIED
    except OSError as exc:
        staged.unlink(missing_ok=True)
        detail = f"neither link nor copy could materialise {source}: {exc}"
        _reject(MECHANISM_FAILED, detail)


def _discard(staged: Path) -> None:
    try:
        staged.unlink()
    except OSError:
        pass


def inject_module(
    source: Path,
    destination: Path,
    requires: Sequence[str] = (),
    *,
    replace: bool = False,
) -> InjectionRecord:
    """Bind ``destination`` to ``source``, never leaving an empty placeholder.

    A non-empty real downstream file is preserved unless ``replace`` is set:
    the lane injects only where the consumer checkout has no module of its
    own, except for a pinned vendor copy that must bind to the PR source.
    Raises :class:`InjectionError` with a named code instead.
    """
    source_sha, _ = _inspect_source(source, requires)
    parent = destination.parent
    # A pre-existing non-empty real file belongs to the downstream checkout and
    # is never overwritten; a symlink (this helper's own output) is refreshed so
    # a moved source cannot survive as a stale shadow.
    if (
        not replace
        and destination.exists()
        and not destination.is_symlink()
        and destination.stat().st_size > 0
    ):
        return InjectionRecord(
            str(destination), PRESERVED, source_sha, _sha256(destination)
        )
    if not parent.is_dir():
        detail = f"{parent} is absent; the checkout lacks that package root"
        _reject(PARENT_MISSING, detail)
    staged = parent / f"{destination.name}{_STAGE_MARK}{os.getpid()}"
    mode = _stage(source, staged)
    if staged.stat().st_size == 0 or _sha256(staged) != source_sha:
        _discard(staged)
        _reject(CONTENT_MISMATCH, f"{staged} does not match {source} after {mode}")
    os.replace(staged, destination)
    if destination.stat().st_size == 0 or _sha256(destination) != source_sha:
        destination.unlink(missing_ok=True)
        _reject(CONTENT_MISMATCH, f"{destination} does not match {source}")
    return InjectionRecord(str(destination), mode, source_sha, _sha256(destination))


def _is_dangling_link(candidate: Path) -> bool:
    return candidate.is_symlink() and not candidate.exists()


def _verify_candidate(
    candidate: Path,
    source: Path,
    source_sha: str,
    requires: Sequence[str],
    *,
    allow_downstream_override: bool,
) -> ResolutionRecord:
    if _is_dangling_link(candidate):
        _reject(SHADOW_DANGLING, f"{candidate} is a dangling link")
    if candidate.is_symlink() and candidate.resolve() != source.resolve():
        detail = f"{candidate} resolves to {candidate.resolve()}, not {source}"
        _reject(SHADOW_WRONG_TARGET, detail)
    if candidate.stat().st_size == 0:
        detail = f"{candidate} shadows the real module and defines nothing"
        _reject(SHADOW_EMPTY, detail)
    names = _defined_names(candidate, SHADOW_UNPARSEABLE)
    digest = _sha256(candidate)
    matches_source = digest == source_sha
    if not matches_source:
        missing = sorted(set(requires) - names)
        if missing:
            detail = f"{candidate} differs from the source and lacks {missing}"
            _reject(SHADOW_MISSING_NAME, detail)
        if not (allow_downstream_override and not candidate.is_symlink()):
            detail = f"{candidate} differs from {source} (digest mismatch)"
            _reject(SHADOW_CONTENT_MISMATCH, detail)
    return ResolutionRecord(
        str(candidate),
        source_sha,
        digest,
        matches_source,
        tuple(sorted(set(requires) & names)),
    )


def verify_resolution(
    source: Path,
    roots: Sequence[Path],
    relative: str,
    requires: Sequence[str] = (),
    *,
    allow_downstream_override: bool = False,
) -> ResolutionRecord:
    """Recompute which file ``relative`` binds under ``roots`` in path order.

    A dangling link on an earlier root fails closed instead of falling through
    to a later root. Digest or symlink-target mismatches fail unless
    ``allow_downstream_override`` admits a preserved downstream-owned file.
    """
    if not relative or relative.startswith("/") or ".." in Path(relative).parts:
        _reject(MODULE_NOT_FOUND, f"{relative!r} is not a relative module path")
    source_sha, _ = _inspect_source(source, requires)
    for root in roots:
        candidate = Path(root) / relative
        if _is_dangling_link(candidate):
            _reject(SHADOW_DANGLING, f"{candidate} is a dangling link")
        if candidate.is_file():
            return _verify_candidate(
                candidate,
                source,
                source_sha,
                requires,
                allow_downstream_override=allow_downstream_override,
            )
    _reject(
        MODULE_NOT_FOUND, f"no root in {[str(r) for r in roots]} resolves {relative}"
    )


_PROBE = """
import importlib
import json
import os
import sys

sys.path.insert(0, sys.argv[1])
try:
    module = importlib.import_module(sys.argv[2])
except Exception as error:
    sys.stdout.write(
        json.dumps({"error": type(error).__name__ + ": " + str(error), "origin": ""})
    )
else:
    origin = getattr(module, "__file__", None) or ""
    if origin:
        origin = os.path.abspath(origin)
    bound = [name for name in sys.argv[3].split(",") if name and hasattr(module, name)]
    sys.stdout.write(json.dumps({"error": "", "origin": origin, "defines": bound}))
""".strip()


def _probe_result(completed: subprocess.CompletedProcess[str]) -> tuple[str, list[str]]:
    """Return the origin and bound names a probe reported, or refuse."""
    if completed.returncode != 0:
        detail = (
            f"probe exited {completed.returncode}: {completed.stderr.strip()[-200:]}"
        )
        _reject(IMPORT_FAILED, detail)
    try:
        report = json.loads(completed.stdout)
    except ValueError as exc:
        _reject(IMPORT_FAILED, f"probe printed no parsable report: {exc}")
    if report.get("error"):
        _reject(IMPORT_FAILED, str(report["error"]))
    origin = str(report.get("origin") or "")
    if not origin:
        _reject(NO_MODULE_ORIGIN, "the imported module reports no __file__")
    defines = [str(name) for name in report.get("defines") or []]
    return origin, defines


def prove_import(
    candidate: Path,
    root: Path,
    module: str,
    requires: Sequence[str] = (),
    *,
    allow_downstream_override: bool = False,
    env: Mapping[str, str] | None = None,
) -> ProvenRecord:
    """Prove a child interpreter binds ``module`` from ``root`` to the candidate.

    ``verify`` compares files on disk; this asks the interpreter, so a stale pin,
    a published Tools wheel, or a candidate that cannot even be imported is
    refused instead of reporting a green lane that never exercised the PR
    (Tools #6557). Byte-code writing stays off so proving cannot dirty the pin the
    install step just validated.
    """
    candidate = Path(candidate)
    root = Path(root)
    candidate_sha, _ = _inspect_source(candidate, requires)
    child_env = {**os.environ, **(env or {})}
    child_env["PYTHONDONTWRITEBYTECODE"] = "1"
    # Absolute before the child starts: the probe reports ``__file__`` relative to
    # its own cwd, so a relative ``--root`` would double the path there.
    root = Path(os.path.abspath(str(root)))
    argv = [sys.executable, "-B", "-c", _PROBE, str(root), module, ",".join(requires)]
    completed = subprocess.run(
        argv,
        capture_output=True,
        text=True,
        cwd=str(root),
        env=child_env,
        check=False,
    )
    origin, defines = _probe_result(completed)
    origin_path = Path(origin)
    # Containment is lexical on purpose: the injector binds a pinned destination to
    # the candidate with a symlink, so resolving links would reject the very shape
    # this lane depends on. The digest comparison below is what proves identity.
    if not origin_path.is_relative_to(root):
        detail = f"{module} binds {origin_path}, which is not under the {root} root"
        _reject(ORIGIN_OUTSIDE_ROOT, detail)
    origin_sha = _sha256(origin_path)
    if origin_sha == candidate_sha:
        return ProvenRecord(origin, candidate_sha, origin_sha, True, tuple(defines))
    if not allow_downstream_override or origin_path.is_symlink():
        detail = f"{module} binds {origin_path}, not the candidate module"
        _reject(STALE_MODULE_RESOLVED, detail)
    missing = sorted(set(requires) - set(defines))
    if missing:
        detail = f"the imported {module} at {origin_path} lacks {missing}"
        _reject(PROVEN_MISSING_NAME, detail)
    return ProvenRecord(origin, candidate_sha, origin_sha, False, tuple(defines))


def _document(kind: str, **fields: object) -> str:
    return json.dumps({"kind": kind, **fields}, sort_keys=True, ensure_ascii=True)


def _run_inject(args: argparse.Namespace) -> int:
    records: list[dict[str, object]] = []
    for destination in args.destination:
        record = inject_module(
            args.source, Path(destination), args.requires, replace=args.replace
        )
        records.append(asdict(record))
    sys.stdout.write(_document("injection", passed=True, records=records) + "\n")
    return 0


def _run_verify(args: argparse.Namespace) -> int:
    record = verify_resolution(
        args.source,
        [Path(root) for root in args.root],
        args.relative,
        args.requires,
        allow_downstream_override=args.allow_downstream_override,
    )
    sys.stdout.write(_document("resolution", passed=True, **asdict(record)) + "\n")
    return 0


def _run_prove(args: argparse.Namespace) -> int:
    record = prove_import(
        args.candidate,
        args.root,
        args.module,
        args.requires,
        allow_downstream_override=args.allow_downstream_override,
    )
    sys.stdout.write(
        _document("candidate_import", passed=True, **asdict(record)) + "\n"
    )
    return 0


_RUNNERS: dict[str, Callable[[argparse.Namespace], int]] = {
    "inject": _run_inject,
    "verify": _run_verify,
    "prove": _run_prove,
}
_KINDS = {
    "inject": "injection",
    "verify": "resolution",
    "prove": "candidate_import",
}


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``inject``, ``verify`` or ``prove`` and print exactly one JSON document."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    inject = commands.add_parser("inject", help="link or copy the real module")
    inject.add_argument("--source", required=True, type=Path)
    inject.add_argument("--destination", required=True, action="append")
    inject.add_argument("--requires", action="append", default=[])
    inject.add_argument(
        "--replace",
        action="store_true",
        help="replace a non-empty regular file at the destination (vendor pin)",
    )
    verify = commands.add_parser("verify", help="recompute the module resolution")
    verify.add_argument("--source", required=True, type=Path)
    verify.add_argument("--root", required=True, action="append")
    verify.add_argument("--relative", required=True)
    verify.add_argument("--requires", action="append", default=[])
    verify.add_argument(
        "--allow-downstream-override",
        action="store_true",
        help="admit a preserved downstream-owned regular file that defines the required names",
    )
    prove = commands.add_parser("prove", help="bind the module in a child interpreter")
    prove.add_argument("--candidate", required=True, type=Path)
    prove.add_argument("--root", required=True, type=Path)
    prove.add_argument("--module", required=True)
    prove.add_argument("--requires", action="append", default=[])
    prove.add_argument(
        "--allow-downstream-override",
        action="store_true",
        help="admit a downstream-owned regular module that defines the required names",
    )
    args = parser.parse_args(argv)
    try:
        return _RUNNERS[args.command](args)
    except InjectionError as exc:
        kind = _KINDS[args.command]
        sys.stdout.write(
            _document(kind, passed=False, code=exc.code, detail=exc.detail) + "\n"
        )
        return 1
    except OSError as exc:
        kind = _KINDS[args.command]
        sys.stdout.write(
            _document(kind, passed=False, code="IO", detail=str(exc)) + "\n"
        )
        return 2


if __name__ == "__main__":
    sys.exit(main())
