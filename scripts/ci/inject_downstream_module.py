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
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, NoReturn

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

_STAGE_MARK = ".inject-tmp"
_READ_CHUNK = 1 << 20
_PROBE_TIMEOUT = 30
_IMPORT_PROBE = (
    "import importlib,json,os,sys\n"
    "req=json.loads(sys.stdin.read());sys.path[:0]=req['sys_path']\n"
    "try:\n mod=importlib.import_module(req['module'])\n"
    "except BaseException as exc:\n"
    " print(json.dumps({'ok':False,'error':f'{type(exc).__name__}: {exc}'}));sys.exit(0)\n"
    "mod_file=getattr(mod,'__file__',None)\n"
    "if not isinstance(mod_file,str) or not mod_file:\n"
    " print(json.dumps({'ok':False,'error':'NO_MODULE_FILE'}));sys.exit(0)\n"
    "lex,res=os.path.abspath(mod_file),os.path.realpath(mod_file)\n"
    "miss=[name for name in req['requires'] if not hasattr(mod,name)]\n"
    "print(json.dumps({'ok':True,'lexical':lex,'resolved':res,"
    "'is_symlink':os.path.islink(lex),'missing':miss}))"
)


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


@dataclass(frozen=True, slots=True)
class ImportProbeSpec:
    """Specification for one isolated consumer-path import probe (#6557)."""

    candidate: Path
    module: str
    path_entries: tuple[Path, ...]
    expected_root: Path | None = None
    requires: tuple[str, ...] = ()
    allow_downstream_override: bool = False
    inherit_pythonpath: bool = True


def _validate_probe(spec: ImportProbeSpec) -> tuple[str, str, tuple[str, ...]]:
    mod, root = spec.module, spec.expected_root
    if (
        not isinstance(mod, str)
        or not mod
        or any(not p.isidentifier() for p in mod.split("."))
    ):
        _reject("INVALID_ARGUMENT", f"invalid dotted module name: {mod!r}")
    if not isinstance(spec.candidate, Path):
        _reject("INVALID_ARGUMENT", "candidate must be Path")
    if not spec.path_entries or any(
        not isinstance(e, Path) or not e.is_dir() for e in spec.path_entries
    ):
        _reject("MISSING_PATH_ENTRY", "every path_entry must be an existing directory")
    if root is not None and (not isinstance(root, Path) or not root.is_dir()):
        _reject("MISSING_PATH_ENTRY", f"invalid expected_root: {root!r}")
    if any(not isinstance(s, str) or not s.isidentifier() for s in spec.requires):
        _reject("INVALID_ARGUMENT", "invalid required symbol")
    cand_sha, _ = _inspect_source(spec.candidate, spec.requires)
    return mod, cand_sha, tuple(spec.requires)


def prove_candidate_import(spec: ImportProbeSpec) -> dict[str, Any]:
    """Import ``spec.module`` in an isolated interpreter and verify origin + digest."""
    mod, cand_sha, syms = _validate_probe(spec)
    sys_path = [os.path.abspath(str(entry)) for entry in spec.path_entries]
    if spec.inherit_pythonpath:
        pp = os.environ.get("PYTHONPATH", "")
        sys_path.extend(os.path.abspath(p) for p in pp.split(os.pathsep) if p)
    inp = json.dumps({"module": mod, "sys_path": sys_path, "requires": list(syms)})
    cmd = [sys.executable, "-I", "-c", _IMPORT_PROBE]
    proc = subprocess.run(
        cmd, input=inp, capture_output=True, text=True, timeout=_PROBE_TIMEOUT
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        _reject("IMPORT_FAILED", (proc.stderr or proc.stdout or "probe failed").strip())
    res: dict[str, Any] = json.loads(proc.stdout.strip().splitlines()[-1])
    if not res.get("ok"):
        err = str(res.get("error", "unknown"))
        _reject("NO_MODULE_FILE" if err == "NO_MODULE_FILE" else "IMPORT_FAILED", err)
    lex, resolved = Path(str(res["lexical"])), Path(str(res["resolved"]))
    is_link, root = bool(res["is_symlink"]), spec.expected_root
    if root is not None and not lex.parent.resolve().is_relative_to(root.resolve()):
        _reject("ORIGIN_OUTSIDE_ROOT", f"{mod} bound {lex}, outside {root}")
    if res["missing"]:
        _reject(SHADOW_MISSING_NAME, f"{mod} ({lex}) lacks {res['missing']}")
    if is_link and resolved != spec.candidate.resolve():
        _reject(SHADOW_WRONG_TARGET, f"{lex} -> {resolved}, not candidate")
    orig_sha = _sha256(resolved)
    matches = orig_sha == cand_sha
    if not matches and not (spec.allow_downstream_override and not is_link):
        _reject(SHADOW_CONTENT_MISMATCH, f"{mod}: {orig_sha[:12]} != {cand_sha[:12]}")
    return {
        "module": mod,
        "origin": str(lex),
        "resolved_origin": str(resolved),
        "candidate_sha256": cand_sha,
        "origin_sha256": orig_sha,
        "matches_candidate": matches,
        "defines": list(syms),
    }


def verify_recorded_proof(
    spec: ImportProbeSpec, claimed: Mapping[str, Any]
) -> dict[str, Any]:
    """Recompute verdict from inputs and reject any forged or drifted record."""
    if not isinstance(claimed, Mapping):
        _reject("INVALID_ARGUMENT", "claimed record must be a mapping")
    actual = prove_candidate_import(spec)
    for field in ("module", "origin_sha256", "candidate_sha256", "matches_candidate"):
        if claimed.get(field) != actual[field]:
            _reject("FORGED_RECORD", f"record mismatch on {field}")
    return actual


def _run_prove_import(args: argparse.Namespace) -> int:
    entries, reqs = tuple(args.path_entry), tuple(args.requires)
    ovr, inh = args.allow_downstream_override, not args.no_inherit_pythonpath
    recs = [
        prove_candidate_import(
            ImportProbeSpec(
                args.source, name, entries, args.expected_root, reqs, ovr, inh
            )
        )
        for name in args.module
    ]
    sys.stdout.write(_document("candidate_import", passed=True, records=recs) + "\n")
    return 0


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


def main(argv: Sequence[str] | None = None) -> int:
    """Run ``inject`` or ``verify`` and print exactly one JSON document."""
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
    prove = commands.add_parser("prove-import", help="prove candidate module import")
    prove.add_argument("--source", required=True, type=Path)
    prove.add_argument("--module", required=True, action="append")
    prove.add_argument("--path-entry", required=True, action="append", type=Path)
    prove.add_argument("--expected-root", type=Path, default=None)
    prove.add_argument("--requires", action="append", default=[])
    prove.add_argument("--allow-downstream-override", action="store_true")
    prove.add_argument("--no-inherit-pythonpath", action="store_true")
    args = parser.parse_args(argv)
    runners = {
        "inject": ("injection", _run_inject),
        "verify": ("resolution", _run_verify),
        "prove-import": ("candidate_import", _run_prove_import),
    }
    kind, runner = runners[args.command]
    try:
        return runner(args)
    except InjectionError as exc:
        sys.stdout.write(
            _document(kind, passed=False, code=exc.code, detail=exc.detail) + "\n"
        )
        return 1
    except OSError as exc:
        sys.stdout.write(
            _document(kind, passed=False, code="IO", detail=str(exc)) + "\n"
        )
        return 2


if __name__ == "__main__":
    sys.exit(main())
