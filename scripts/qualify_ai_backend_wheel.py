#!/usr/bin/env python3
"""Qualify ``ai_backend`` wheels on the native OS this script runs on (Tools #5684).

``maturin-ai-backend.yml`` builds ``ai_backend`` wheels on the Linux fleet only and
the org has no authorised native Windows/macOS runner, so those wheels are
unqualified. The issue forbids inventing capacity, so this harness collects the
evidence on a real workstation instead.

These rules are enforced by code, not prose: a wheel that is not a build of the
``ai_backend`` crate is refused outright (another project's ``win_amd64`` wheel is
not this one's native evidence), a wheel of any other release than the crate's
pyproject version is refused the same way, a wheel whose platform tags are foreign to the
host raises :class:`NativeMismatchError` (a ``manylinux`` wheel filed under a
Windows label is the fake pass #5684 warns about), a record whose interpreter is
not a release of the Python row it is filed under is refused by the producer and
dropped by the consumer, the two recorded architecture names must resolve to one
CPU family and the recorded tag lists must be tag lists of the wheel named, a
record whose interpreter path the claiming OS cannot print is dropped the same
way, a record whose wheel handle is not the artifact its own system, Python row
and host family upload is dropped the same way, a record that omits any
provenance field carries no auditable evidence, and a system stays ``OPEN`` until
every documented Python version has a passing native build. An interpreter only counts once it has actually built a clean venv,
because a launcher can report a version it cannot serve.

Evidence written on one host retains the other platforms' records from
``--retain-from`` (default: the committed crate evidence), while the host's own
records are replaced. A macOS run therefore cannot erase the Windows matrix, and a
failed macOS run cannot keep an old macOS pass alive.

``--require-platform`` is the dispatch contract: a run asked for macOS refuses to
write anything unless the host really reports Darwin, so a renamed Linux or
Windows build can never be filed under another platform's name.

    python scripts/qualify_ai_backend_wheel.py --outdir dist/native-evidence
"""

from __future__ import annotations

import argparse
import functools
import itertools
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from collections.abc import Iterable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# datetime.UTC exists only from 3.11, and 3.10 is one of the interpreter
# versions this harness qualifies, so the harness itself must also run under it.
UTC = timezone.utc  # noqa: UP017

REPO_ROOT = Path(__file__).resolve().parents[1]
CRATE_DIR = REPO_ROOT / "rust_core" / "ai_backend"
NATIVE_WHEEL_EVIDENCE = CRATE_DIR / "native-wheel-evidence.json"
_SUMMARY_ROWS = (
    ("Windows", "Native Windows Python matrix"),
    ("Darwin", "Native macOS Python matrix"),
)
WHEEL_SMOKE = "tests/shared/python/ai/test_rust_adapter_wheel_smoke.py"
DOCUMENTED_SYSTEMS = ("Linux", "Windows", "Darwin")
DOCUMENTED_PYTHONS = ("3.10", "3.11", "3.12", "3.13")
ORACLE_IDS = ("1_native", "2_install", "4_exports", "5_rust_path", "7_mismatch")
QUALIFIED, OPEN = "QUALIFIED", "OPEN"
WHEEL_OS_TAG_PREFIXES: dict[str, tuple[str, ...]] = {
    "Linux": ("manylinux", "musllinux", "linux"),
    "Windows": ("win",),
    "Darwin": ("macosx", "darwin"),
}
# The distribution whose wheels count. Platform and interpreter tags say *where*
# a wheel ran; only the name says *what* ran, and #5684 qualifies ``ai_backend``.
QUALIFIED_DISTRIBUTION = "ai_backend"
# PEP 427 escapes runs of ``-``, ``_`` and ``.`` in the distribution name to a
# single ``_`` and PEP 503 compares case-insensitively, so one canonical form is
# compared rather than the literal crate spelling.
_DISTRIBUTION_SEPARATORS = re.compile(r"[-_.]+")
# pip's own refusal wording. It is the only output that proves an interpreter
# rejected a wheel on its platform tags rather than failing before the check.
INCOMPATIBLE_WHEEL_MARKERS = ("is not a supported wheel on this platform",)
# OS-reported architecture -> wheel-tag family. A wheel tag and the host must
# name the same family or the record is not native evidence.
_ARCH_FAMILIES = {
    "amd64": "x86_64",
    "x86_64": "x86_64",
    "x64": "x86_64",
    "arm64": "arm64",
    "aarch64": "arm64",
}
# Longest token first so macosx_13_0_x86_64 is not read as "64".
_ARCH_TOKENS = (
    ("universal2", frozenset({"x86_64", "arm64"})),
    ("x86_64", frozenset({"x86_64"})),
    ("aarch64", frozenset({"arm64"})),
    ("amd64", frozenset({"x86_64"})),
    ("arm64", frozenset({"arm64"})),
    ("i686", frozenset({"x86"})),
)
# Spellings ``platform.machine()`` actually prints per OS. The family table above
# cannot tell a foreign host apart because x86_64 and AMD64 are the same family,
# so a Linux wheel renamed to win_amd64 keeps qualifying unless the host name is
# bound to the OS that claims it (#5684). The matrix validator's _RUNNER_ARCH is
# the same contract; a test locks the two together.
OS_REPORTED_MACHINES: dict[str, frozenset[str]] = {
    "Linux": frozenset({"x86_64", "aarch64"}),
    "Windows": frozenset({"AMD64", "ARM64"}),
    "Darwin": frozenset({"arm64", "x86_64"}),
}
_CASED_MACHINE_NAMES = {
    system: frozenset(name.casefold() for name in names)
    for system, names in OS_REPORTED_MACHINES.items()
}


def machine_is_reported_by(machine: Any, system: str) -> bool:
    """True when ``system`` can print ``machine`` as its own architecture name.

    Postcondition: only a non-blank string naming one of that OS's reported
    spellings qualifies; an unknown system, a non-string or a blank value is
    never a match, so evidence with a missing host name fails closed.
    """
    if not isinstance(machine, str):
        return False
    name = machine.strip().casefold()
    return bool(name) and name in _CASED_MACHINE_NAMES.get(system, frozenset())


_WINDOWS_EXECUTABLE_SUFFIX = ".exe"
_WINDOWS_DRIVE_RE = re.compile(r"[A-Za-z]:")
# ``python``, ``python3`` or ``python3.12``: the launcher names CPython installs.
_INTERPRETER_NAME_RE = re.compile(r"python(?:3|(3\.\d+))?", re.IGNORECASE)


def interpreter_path_is_native_to(
    executable: Any, system: str, python_version: Any
) -> bool:
    """True when ``system`` can print ``executable`` as this Python's path.

    The path must follow one OS layout: Windows is never rooted at ``/``, POSIX
    has no drive or backslash, and neither mixes separators. Its final component
    must be ``python``, ``python3`` or ``python3.12``-style, with ``.exe`` on Windows
    only, so another program or a bare ``.exe`` is refused (#5684). Directories
    are not interpreted, which keeps the public artifact's redacted relative
    venv spellings admissible.
    Postcondition: a versioned name must agree with ``python_version``; when that
    is absent or unusable the versioned name is refused, while an unversioned
    name states no series to contradict. A non-string, a blank value or an
    undocumented system is never a match, so such a record fails closed.
    """
    if not isinstance(executable, str) or system not in DOCUMENTED_SYSTEMS:
        return False
    path = executable.strip()
    if "/" in path and "\\" in path:
        return False
    name = re.split(r"[/\\]", path)[-1]
    if system == "Windows":
        if path.startswith("/") or not name.lower().endswith(
            _WINDOWS_EXECUTABLE_SUFFIX
        ):
            return False
        name = name[: -len(_WINDOWS_EXECUTABLE_SUFFIX)]
    elif "\\" in path or _WINDOWS_DRIVE_RE.match(path):
        return False
    match = _INTERPRETER_NAME_RE.fullmatch(name)
    if match is None:
        return False
    series = match.group(1)
    return series is None or interpreter_reports_series(python_version, series)


# ``sys.version`` (what the CI evidence step stores) and ``sys.version.split()``
# (what the local probe stores) both open with the release, so one leading
# ``major.minor`` pair is the whole contract, with an optional patch number.
_RELEASE_PREFIX_RE = re.compile(r"^\s*(\d+)\.(\d+)(?:\.\d+)?")


def interpreter_reports_series(recorded: Any, requested: str) -> bool:
    """True when ``recorded`` names a release inside the ``requested`` series.

    ``requested`` is the matrix row; ``recorded`` is what the interpreter that
    actually built and imported the wheel called itself. Only a two-part
    ``major.minor`` string matches, so a non-string (including ``bool`` and
    ``float``), a blank, a bare ``3.1`` or any other series is never a match --
    a row may not be filled by evidence from an interpreter it does not name
    (#5684).
    """
    if not isinstance(recorded, str):
        return False
    match = _RELEASE_PREFIX_RE.match(recorded)
    if match is None:
        return False
    wanted = _RELEASE_PREFIX_RE.match(requested)
    if wanted is None:
        return False
    return match.group(1, 2) == wanted.group(1, 2)


def arch_names_describe_one_family(runner_arch: Any, machine: Any) -> bool:
    """True when both recorded architecture names resolve to the same CPU family.

    ``runner_arch`` arrives in the CI runner vocabulary (``X64``) and ``machine``
    in the OS vocabulary (``AMD64``), so families -- not spellings -- are
    compared. Postcondition: a non-string, blank or unknown name never agrees
    with anything, so one record cannot name two hosts or invent an
    architecture nobody printed (#5684).
    """
    if not isinstance(runner_arch, str) or not isinstance(machine, str):
        return False
    family = _architecture_family(runner_arch)
    return family is not None and family == _architecture_family(machine)


# Asked of every candidate path: the launcher's answer is not proof of release.
_VERSION_PROBE = "import sys; print('%d.%d' % sys.version_info[:2])"
# Key names the workflow's "Record native wheel evidence" step writes, so local and
# CI evidence stay readable by the same consumer.
CI_COMPATIBLE_EVIDENCE_KEYS = frozenset(
    "runner_os runner_arch machine python_executable python_version wheel_file "
    "wheel_tags compatible_tags".split()
)
# The retained wheel is addressed by name, so the record has to carry the handle
# its own facts produce. ``build-wheels`` uploads exactly this spelling, which a
# test pins so a CI rename cannot silently orphan every committed handle.
ARTIFACT_NAME_TEMPLATE = "wheel-{system}-{runner_arch}-py{python_version}"
# The architecture accepts ``_`` because ``runner.arch``/``machine`` spell the
# x86 family as ``x86_64`` as well as ``AMD64``.
_ARTIFACT_HANDLE_RE = re.compile(
    r"^wheel-(?P<system>[A-Za-z]+)-(?P<arch>[A-Za-z0-9_]+)-py(?P<version>\d+\.\d+)$"
)
# Runs in the clean venv, where pip's vendored packaging is the only parser -- the
# same one the CI evidence step uses.
_IDENTITY_PROBE = """
import json, platform, sys
from pip._vendor.packaging.tags import sys_tags
from pip._vendor.packaging.utils import parse_wheel_filename
tags = parse_wheel_filename(sys.argv[1])[3]
print(json.dumps({"runner_os": platform.system(), "runner_arch": platform.machine(),
    "machine": platform.machine(), "python_executable": sys.executable,
    "python_version": sys.version.split()[0], "wheel_file": sys.argv[1],
    "wheel_tags": sorted(str(t) for t in tags),
    "compatible_tags": sorted(str(t) for t in tags & set(sys_tags()))}))
"""


class NativeMismatchError(RuntimeError):
    """The wheel is not native ``ai_backend`` evidence for the system claiming it."""


def _pep427_fields(wheel_file: Any) -> list[str]:
    """The five PEP 427 basename fields; a non-wheel raises ValueError.

    Every wheel reader in this module funnels through here, so the type check
    lives once at the boundary instead of in each caller.
    """
    if not isinstance(wheel_file, str):
        raise ValueError(f"{wheel_file!r} is not a wheel basename (expected a string)")
    stem = Path(wheel_file).name
    fields = stem.removesuffix(".whl").split("-") if stem.endswith(".whl") else []
    if len(fields) != 5:
        raise ValueError(
            f"{wheel_file!r} is not a PEP 427 name: name-version-python-abi-platform.whl"
        )
    return fields


def wheel_platform_tags(wheel_file: str) -> tuple[str, ...]:
    """Platform tags of a PEP 427 wheel basename; a non-wheel raises ValueError."""
    return tuple(_pep427_fields(wheel_file)[4].split("."))


def wheel_python_abi_tag(wheel_file: str) -> str:
    """The ``python-abi`` pair a PEP 427 basename declares, e.g. ``cp313-cp313``."""
    interp_tag, abi_tag = _pep427_fields(wheel_file)[2:4]
    return f"{interp_tag}-{abi_tag}"


def _canonical_distribution(name: Any) -> str:
    """PEP 503 canonical form of a distribution name; a non-string is no name."""
    if not isinstance(name, str):
        return ""
    return _DISTRIBUTION_SEPARATORS.sub("_", name.strip()).lower()


def wheel_is_under_qualification(wheel_file: Any) -> bool:
    """True when ``wheel_file`` is a build of the distribution #5684 qualifies.

    Precondition: ``wheel_file`` is a PEP 427 basename; anything else (a non-string,
    a blank, a path that is not a wheel) raises :class:`ValueError`, so a malformed
    record cannot quietly read as "not the crate" or as "the crate".
    Postcondition: only the distribution half is compared, so ``ai_backend_utils``
    is not ``ai_backend`` and ``AI_Backend`` is.
    """
    declared = _pep427_fields(wheel_file)[0]
    return _canonical_distribution(declared) == _canonical_distribution(
        QUALIFIED_DISTRIBUTION
    )


CRATE_PYPROJECT = CRATE_DIR / "pyproject.toml"
# Maturin stamps the [project] version into the wheel basename; the Cargo
# workspace version is a different release line, so this file is the source.
_PROJECT_TABLE_RE = re.compile(r"^\[project\]\s*$(.*?)^\[", re.MULTILINE | re.DOTALL)
_PROJECT_VERSION_RE = re.compile(r"""^version\s*=\s*["']([^"']+)["']""", re.MULTILINE)
_RELEASE_RE = re.compile(r"^\d+\.\d+\.\d+$")


@functools.lru_cache(maxsize=1)
def crate_release() -> str:
    """The release maturin stamps into ``ai_backend`` wheels.

    Parsed with a regex, not tomllib: Python 3.10 is in this harness's matrix
    and tomllib is 3.11+ only. Raises :class:`ValueError` when the pyproject
    declares no plain ``major.minor.patch`` release, so a malformed manifest
    fails closed instead of qualifying whatever release a record claims.
    """
    text = CRATE_PYPROJECT.read_text(encoding="utf-8")
    table = _PROJECT_TABLE_RE.search(text)
    declared = _PROJECT_VERSION_RE.search(table.group(1)) if table else None
    release = declared.group(1).strip() if declared else ""
    if not _RELEASE_RE.match(release):
        raise ValueError(
            f"{CRATE_PYPROJECT} declares no major.minor.patch [project] version"
        )
    return release


def wheel_version(wheel_file: Any) -> str:
    """The version half of a PEP 427 basename; a non-wheel raises ValueError."""
    return _pep427_fields(wheel_file)[1]


def wheel_is_current_release(wheel_file: Any) -> bool:
    """True when ``wheel_file`` declares exactly :func:`crate_release`.

    Precondition: ``wheel_file`` is a PEP 427 basename; anything else raises
    :class:`ValueError` via :func:`_pep427_fields`, so a bool/NaN/inf/wrong-type
    name can never read as the current release. PEP 427 escapes runs of
    non-alphanumeric separators in the version to ``_``, so both halves are
    escaped before comparing; ``2.1.0rc1`` and ``2.1.0+local`` are not ``2.1.0``.
    """
    declared = re.sub(r"[-+]", "_", wheel_version(wheel_file))
    return declared == re.sub(r"[-+]", "_", crate_release())


def _tag_names_wheel(tag: Any, abi_pair: str, platforms: set[str]) -> bool:
    """True when ``tag`` is the wheel's own ``python-abi-platform`` spelling."""
    if not isinstance(tag, str):
        return False
    return tag.startswith(f"{abi_pair}-") and tag.rsplit("-", 1)[-1] in platforms


def tags_describe_wheel(wheel_tags: Any, compatible_tags: Any, wheel_file: str) -> bool:
    """True when both recorded tag lists describe the wheel the record names.

    Precondition: ``wheel_file`` is a PEP 427 basename; a non-wheel raises
    ValueError. Postcondition: ``wheel_tags`` must be a non-empty list whose
    every entry is one of that wheel's own tags, and every compatible tag must
    be among them. Both lists come from the same probe run, which files every
    tag of the wheel it parsed, so a record that splits them was edited after
    collection (#5684).
    """
    abi_pair = wheel_python_abi_tag(wheel_file)
    platforms = set(wheel_platform_tags(wheel_file))
    if not isinstance(wheel_tags, list) or not wheel_tags:
        return False
    if not all(_tag_names_wheel(tag, abi_pair, platforms) for tag in wheel_tags):
        return False
    if not isinstance(compatible_tags, list) or not compatible_tags:
        return False
    return set(compatible_tags) <= set(wheel_tags)


def native_platform_prefixes(system: str) -> tuple[str, ...]:
    """Wheel platform-tag prefixes that count as native for ``system``."""
    try:
        return WHEEL_OS_TAG_PREFIXES[system]
    except KeyError:
        listed = ", ".join(DOCUMENTED_SYSTEMS)
        raise ValueError(
            f"unknown system {system!r}; native tags are declared only for {listed}"
        ) from None


def wheel_is_native(wheel_file: str, system: str) -> bool:
    """True when one of the wheel's platform tags belongs to ``system``."""
    prefixes = native_platform_prefixes(system)
    return any(
        t.startswith(p) for t in wheel_platform_tags(wheel_file) for p in prefixes
    )


def evidence_record(
    facts: dict[str, Any],
    *,
    python_requested: str,
    oracles: dict[str, str],
    notes: str = "",
) -> dict[str, Any]:
    """Compose one record from a clean-venv probe, rejecting a foreign wheel.

    Precondition: ``facts`` carries every ``CI_COMPATIBLE_EVIDENCE_KEYS`` entry.
    Raises :class:`NativeMismatchError` when the wheel is not a build of
    :data:`QUALIFIED_DISTRIBUTION`, when it is not native to the OS in ``facts``,
    when that OS cannot report the recorded machine name, when the two recorded
    architecture names disagree, when the recorded interpreter is not a release
    of ``python_requested``, or when the tag lists do not describe ``wheel_file``
    -- another project's wheel must never stand in for this one, a renamed Linux
    wheel must never be filed as a Windows build, and a 3.12 run must never be
    filed as the 3.13 row.
    """
    absent = CI_COMPATIBLE_EVIDENCE_KEYS - set(facts)
    if absent:
        raise ValueError(f"probe facts lack {', '.join(sorted(absent))}")
    system, wheel_file = str(facts["runner_os"]), str(facts["wheel_file"])
    if not wheel_is_under_qualification(wheel_file):
        raise NativeMismatchError(
            f"{wheel_file} is not a build of {QUALIFIED_DISTRIBUTION}, so it is "
            "not evidence about the distribution this matrix qualifies"
        )
    if not wheel_is_current_release(wheel_file):
        raise NativeMismatchError(
            f"{wheel_file} is not the {QUALIFIED_DISTRIBUTION} {crate_release()} "
            "wheel, so it cannot qualify this release"
        )
    if not wheel_is_native(wheel_file, system):
        foreign = ".".join(wheel_platform_tags(wheel_file))
        raise NativeMismatchError(
            f"{wheel_file} tags {foreign} are foreign to {system}"
        )
    if not machine_is_reported_by(facts["machine"], system):
        raise NativeMismatchError(
            f"{facts['machine']!r} is not a machine name {system} reports"
        )
    if not arch_names_describe_one_family(facts["runner_arch"], facts["machine"]):
        raise NativeMismatchError(
            f"runner architecture {facts['runner_arch']!r} and host machine "
            f"{facts['machine']!r} do not name one CPU family"
        )
    if not interpreter_reports_series(facts["python_version"], python_requested):
        raise NativeMismatchError(
            f"interpreter {facts['python_version']!r} is not a Python "
            f"{python_requested} release, so it cannot qualify that row"
        )
    if not interpreter_path_is_native_to(
        facts["python_executable"], system, facts["python_version"]
    ):
        raise NativeMismatchError(
            f"interpreter path {facts['python_executable']!r} is not one Python "
            f"{facts['python_version']!r} can print on {system}, so this is not "
            f"native {system} evidence"
        )
    if not tags_describe_wheel(
        facts["wheel_tags"], facts["compatible_tags"], wheel_file
    ):
        raise NativeMismatchError(
            f"{wheel_file}: the recorded wheel/compatible tags are not tag lists "
            "of the wheel this record names"
        )
    failed = [oid for oid in ORACLE_IDS if oracles.get(oid) != "PASS"]
    extra = {
        "system": system,
        "python_requested": python_requested,
        "native": True,
        "source": "local",
        "notes": notes,
        "oracles": dict(oracles),
        "artifact_name": ARTIFACT_NAME_TEMPLATE.format(
            system=system,
            runner_arch=facts["runner_arch"],
            python_version=python_requested,
        ),
        "failed_oracles": failed,
        "qualified": not failed,
    }
    return {**facts, **extra}


def _failed_oracles(record: dict[str, Any]) -> list[str]:
    """Oracle ids not recorded as ``PASS``; a missing/non-dict map fails all.

    Recomputed from the record's own oracle results: the stored ``qualified``
    flag and ``failed_oracles`` list are claims a hand-edited record can forge,
    so neither is trusted here (#5684). A non-string oracle value (``bool``,
    NaN, a number) is not the string ``"PASS"`` and so counts as failed.
    """
    oracles = record.get("oracles")
    if not isinstance(oracles, dict):
        return list(ORACLE_IDS)
    return [oid for oid in ORACLE_IDS if oracles.get(oid) != "PASS"]


def platform_verdicts(
    records: list[dict[str, Any]],
    systems: tuple[str, ...] = DOCUMENTED_SYSTEMS,
    python_versions: tuple[str, ...] = DOCUMENTED_PYTHONS,
) -> dict[str, str]:
    """QUALIFIED only on a passing native wheel for every documented version.

    Qualification is recomputed from each record's oracle results rather than
    its stored flag, so a record claiming ``qualified`` over a failed or
    missing oracle stays ``OPEN`` (#5684). Passing versions additionally come
    only from :func:`_trusted_native_records`, so all-PASS oracles over a
    foreign, other-project, other-release or host-mismatched wheel cannot
    qualify either; the raw attempts are kept only to name the OPEN reason.
    """
    trusted = _trusted_native_records(records)
    verdicts: dict[str, str] = {}
    for system in systems:
        attempts = [
            r for r in records if isinstance(r, dict) and r.get("system") == system
        ]
        passing = sorted(
            {
                str(r["python_requested"])
                for r in trusted
                if r.get("system") == system and "python_requested" in r
            }
        )
        missing = [v for v in python_versions if v not in passing]
        if passing and not missing:
            verdict = QUALIFIED
        elif passing:
            verdict = (
                f"{OPEN} - Python {' '.join(passing)} only, missing {' '.join(missing)}"
            )
        elif attempts:
            detail = ", ".join(_failed_oracles(attempts[0]))
            verdict = (
                f"{OPEN} - native build failed ({detail or 'no trusted native wheel'})"
            )
        else:
            verdict = f"{OPEN} - no native build evidence from this host"
        verdicts[system] = verdict
    return verdicts


def _run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
    kwargs.setdefault("cwd", str(REPO_ROOT))
    # maturin prints emoji, which the Windows default cp1252 codec cannot decode.
    return subprocess.run(
        cmd,
        capture_output=True,
        check=False,
        timeout=1800,
        text=True,
        encoding="utf-8",
        errors="replace",
        **kwargs,
    )


def _tail(proc: subprocess.CompletedProcess[str] | None, fallback: str) -> str:
    if proc is None:
        return fallback
    lines = (proc.stderr or proc.stdout).strip().splitlines()
    return lines[-1][:140] if lines else fallback


def _candidate_launchers(version: str) -> list[list[str]]:
    """How this host could yield ``version``, best source first.

    A versioned name is looked up rather than executed, so a stub that only
    opens the app store (the Windows ``python3`` alias) can never be probed and
    an absent interpreter is never invented.
    """
    show = "import sys; print(sys.executable)"
    launchers: list[list[str]] = []
    uv = shutil.which("uv")
    if uv:
        launchers.append([uv, "python", "find", version])
    if os.name == "nt":
        launchers.append(["py", f"-{version}", "-c", show])
    pathed = shutil.which(f"python{version}")
    if pathed:
        launchers.append([pathed, "-c", show])
    return launchers


def _reports_version(executable: str, version: str) -> bool:
    """True only for an existing interpreter that calls itself ``version``.

    A launcher that prints a path is not proof of the release behind it, and
    filing 3.11 coverage under a 3.12 row is the same fake pass #5684 is about.
    """
    if not executable or not Path(executable).is_file():
        return False
    probe = _run([executable, "-c", _VERSION_PROBE])
    lines = probe.stdout.strip().splitlines()
    return probe.returncode == 0 and bool(lines) and lines[-1] == version


def resolve_interpreter(version: str) -> str | None:
    """Absolute path to the requested CPython, or None when it is absent.

    This is the best-*reported* interpreter, which need not be a usable one;
    :func:`interpreter_candidates` is the answer for a caller that has to build
    with the interpreter it selected.
    """
    return next(interpreter_candidates(version), None)


def interpreter_candidates(version: str) -> Iterator[str]:
    """Yield each interpreter this host reports as ``version``, best source first.

    uv-managed installs come first: the Windows ``py`` launcher also enumerates
    interpreters parked in a CI runner's ``_work/_tool`` directory, which that
    runner can delete mid-qualification. A plain ``python<version>`` on ``PATH``
    closes the gap for a Mac or Linux box with python.org/Homebrew CPython and
    no uv, which previously resolved to nothing and left Darwin permanently OPEN.

    Lazy by design: a shim can report a version it cannot serve, and the caller
    stops as soon as one candidate proves usable, so a working uv install never
    pays for a second launcher.
    """
    seen: set[str] = set()
    for cmd in _candidate_launchers(version):
        proc = _run(cmd)
        path = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
        if (
            proc.returncode == 0
            and _reports_version(path, version)
            and path not in seen
        ):
            seen.add(path)
            yield path


def _clean_venv(python: str, venv_dir: Path) -> Path | None:
    """The venv interpreter ``python`` produces, or None when it cannot make one.

    A launcher whose base executable is missing answers the version probe and then
    dies inside ``venv``'s own ``ensurepip`` step. Every oracle past resolution
    runs in that venv, so building it -- not the version it reports -- is the
    proof that an interpreter can carry #5684's evidence.
    """
    shutil.rmtree(venv_dir, ignore_errors=True)
    windows = os.name == "nt"
    venv_python = (
        venv_dir
        / ("Scripts" if windows else "bin")
        / ("python.exe" if windows else "python")
    )
    if _run([python, "-m", "venv", str(venv_dir)]).returncode != 0:
        return None
    return venv_python if venv_python.is_file() else None


def _first_clean_venv(
    candidates: Iterable[str], venv_dir: Path
) -> tuple[str, str] | None:
    """First candidate that builds a usable venv, as (interpreter, venv python)."""
    for python in candidates:
        venv_python = _clean_venv(python, venv_dir)
        if venv_python is not None:
            return python, str(venv_python)
    return None


def _verdict(ok: bool, detail: str) -> str:
    return "PASS" if ok else f"FAIL ({detail})"


def mismatch_verdict(
    *, exit_code: int, pip_text: str, other_version: str, version: str
) -> str:
    """Grade oracle 7 on what pip actually said, not on a non-zero exit.

    A bare non-zero exit is ambiguous: a missing pip module, an unrecognised
    flag and a network fault all exit non-zero without ever comparing tags, so
    treating any of them as "the wheel was rejected" fails open and can qualify
    a platform on an unrun oracle. Only pip naming a platform refusal passes;
    an accepted wheel fails; anything else is NOT_RUN, which
    :func:`evidence_record` already refuses to count as a pass.
    """
    if exit_code == 0:
        return _verdict(False, f"{other_version} took {version} wheel")
    if any(marker in pip_text for marker in INCOMPATIBLE_WHEEL_MARKERS):
        return "PASS"
    return f"NOT_RUN (no tag refusal from pip, exit {exit_code})"


def qualify_interpreter(
    version: str, outdir: Path, *, other_version: str
) -> tuple[dict[str, Any] | None, list[str]]:
    """Build, clean-install and probe one interpreter; never infer the result."""
    candidates = iter(interpreter_candidates(version))
    reported = next(candidates, "")
    if not reported:
        return None, [f"Python {version}: interpreter not found on this host"]
    venv_dir = outdir / "venv" / version
    selected = _first_clean_venv(itertools.chain((reported,), candidates), venv_dir)
    if selected is None:
        return None, [
            f"Python {version}: no interpreter reporting {version} on this host can "
            "create a clean virtualenv"
        ]
    python, venv_python = selected
    other_python = resolve_interpreter(other_version)

    dist_dir = outdir / "dist" / version
    shutil.rmtree(dist_dir, ignore_errors=True)
    maturin = [
        "-m",
        "maturin",
        "build",
        "--release",
        "--features=python,extension-module",
    ]
    build = _run(
        [sys.executable, *maturin, "-i", python, "--out", str(dist_dir)],
        cwd=str(CRATE_DIR),
    )
    wheels = sorted(dist_dir.glob("*.whl")) if build.returncode == 0 else []
    if len(wheels) != 1:
        return None, [f"Python {version}: build failed ({_tail(build, 'no wheel')})"]
    wheel = wheels[0]

    install = _run([venv_python, "-m", "pip", "install", "--no-index", str(wheel)])
    facts: dict[str, Any] = {}
    if install.returncode == 0:
        probe = _run([venv_python, "-c", _IDENTITY_PROBE, wheel.name])
        try:
            facts = json.loads(probe.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            facts = {}
    system = str(facts.get("runner_os", ""))
    native = system in WHEEL_OS_TAG_PREFIXES and wheel_is_native(wheel.name, system)

    # Oracles 4 and 5 reuse the repo's own wheel gate, so there is one source of
    # truth for "the extension imports and the Rust adapter path actually ran".
    paths = os.pathsep.join([str(REPO_ROOT), str(REPO_ROOT / "src")])
    env = dict(os.environ, AI_BACKEND_WHEEL_REQUIRED="1", PYTHONPATH=paths)
    tool = _run([venv_python, "-m", "pip", "install", "-q", "pytest"])
    base = [venv_python, "-m", "pytest", WHEEL_SMOKE]
    quiet = ["-q", "--noconftest", "-o", "addopts="]
    gate = _run(base + quiet, env=env) if facts and tool.returncode == 0 else None
    gate_ok = gate is not None and gate.returncode == 0
    if other_python is None or other_python == python:
        mismatch = f"NOT_RUN (no second interpreter beside Python {version})"
    else:
        cmd = [
            other_python,
            "-m",
            "pip",
            "install",
            "--no-deps",
            "--dry-run",
            str(wheel),
        ]
        refusal = _run(cmd)
        mismatch = mismatch_verdict(
            exit_code=refusal.returncode,
            pip_text=f"{refusal.stdout or ''}{refusal.stderr or ''}",
            other_version=other_version,
            version=version,
        )
    why_gate = _tail(gate, "wheel never installed")
    checked = {
        "1_native": (
            native and bool(facts.get("compatible_tags")),
            f"not native to {system or 'probe'}",
        ),
        "2_install": (
            bool(facts) and install.returncode == 0,
            f"pip exit {install.returncode}",
        ),
        "4_exports": (gate_ok, why_gate),
        "5_rust_path": (gate_ok, why_gate),
    }
    oracles = {oid: _verdict(ok, why) for oid, (ok, why) in checked.items()}
    oracles["7_mismatch"] = mismatch
    if not native:
        return None, [
            f"Python {version}: {wheel.name} is foreign to {system or 'probe'}"
        ]
    notes = f"interpreter: {python}; venv: {venv_dir}"
    record = evidence_record(
        facts, python_requested=version, oracles=oracles, notes=notes
    )
    gaps = (
        []
        if record["qualified"]
        else [f"Python {version}: {', '.join(record['failed_oracles'])}"]
    )
    return record, gaps


def _wheel_matches_python(wheel_file: str, version: str) -> bool:
    """True when the PEP 427 python and abi tags are exactly ``cpXY``."""
    fields = Path(wheel_file).name.removesuffix(".whl").split("-")
    tag = "cp" + version.replace(".", "")
    return len(fields) == 5 and fields[2] == tag and fields[3] == tag


def _architecture_family(value: str) -> str | None:
    """Normalise an OS-reported architecture to a wheel-tag family."""
    return _ARCH_FAMILIES.get(value.strip().lower())


def _wheel_architecture_families(wheel_file: str) -> set[str]:
    """Architecture families the wheel's platform tags can run on."""
    families: set[str] = set()
    for tag in wheel_platform_tags(wheel_file):
        for token, token_families in _ARCH_TOKENS:
            if tag == token or tag.endswith(f"_{token}"):
                families |= token_families
                break
    return families


def _record_matches_host(record: dict[str, Any], wheel_file: str) -> bool:
    """Compatible tags and host architecture must describe this wheel.

    A record that claims a foreign compatible tag, a compatible tag for another
    interpreter, or a wheel the recorded host cannot run, is the renamed-wheel
    fake pass #5684 warns about.
    """
    compatible = record.get("compatible_tags")
    if not isinstance(compatible, list) or not compatible:
        return False
    wheel_platforms = set(wheel_platform_tags(wheel_file))
    abi_pair = wheel_python_abi_tag(wheel_file)
    for tag in compatible:
        if not _tag_names_wheel(tag, abi_pair, wheel_platforms):
            return False
    host = _architecture_family(str(record.get("machine", "")))
    return host is not None and host in _wheel_architecture_families(wheel_file)


def artifact_names_record(record: Any) -> bool:
    """True when ``record`` names the retained wheel its own facts upload.

    The handle is the thing a reviewer downloads, so it has to be the one this
    record's system, Python row and host family spell: ``wheel-Linux-X64-py3.11``
    filed under a Windows 3.13 row sends the audit to another cell's wheel, which
    is the untraceable "retained" claim #5684 is about. The architecture is
    compared by CPU family rather than spelling because CI names the artifact
    from ``runner.arch`` (``X64``) while the OS prints ``machine`` (``AMD64``),
    the same equivalence :func:`arch_names_describe_one_family` already grants.
    Postcondition: a missing, blank, non-string or foreign-shaped handle never
    names a record, so such a record fails closed.
    """
    if not isinstance(record, dict):
        return False
    handle = record.get("artifact_name")
    if not isinstance(handle, str):
        return False
    named = _ARTIFACT_HANDLE_RE.match(handle.strip())
    if named is None:
        return False
    host = _architecture_family(str(record.get("machine", "")))
    return (
        named.group("system") == str(record.get("system", ""))
        and named.group("version") == str(record.get("python_requested", ""))
        and host is not None
        and host == _architecture_family(named.group("arch"))
    )


def _trusted_native_records(records: list[Any]) -> list[dict[str, Any]]:
    """Keep records a committed file may use. Ignore a stored qualified flag."""
    trusted: list[dict[str, Any]] = []
    for record in records:
        if not isinstance(record, dict):
            continue
        system = str(record.get("system", ""))
        version = str(record.get("python_requested", ""))
        wheel = str(record.get("wheel_file", ""))
        oracles = record.get("oracles")
        runner_os = record.get("runner_os")
        if CI_COMPATIBLE_EVIDENCE_KEYS - set(record):
            continue
        if system not in DOCUMENTED_SYSTEMS or version not in DOCUMENTED_PYTHONS:
            continue
        if runner_os is not None and str(runner_os) != system:
            continue
        if not machine_is_reported_by(record.get("machine"), system):
            continue
        if not arch_names_describe_one_family(
            record.get("runner_arch"), record.get("machine")
        ):
            continue
        if not interpreter_reports_series(record.get("python_version"), version):
            continue
        if not interpreter_path_is_native_to(
            record.get("python_executable"), system, record.get("python_version")
        ):
            continue
        if not artifact_names_record(record):
            continue
        if not isinstance(oracles, dict):
            continue
        if any(oracles.get(oracle_id) != "PASS" for oracle_id in ORACLE_IDS):
            continue
        if not _wheel_matches_python(wheel, version):
            continue
        try:
            subject = wheel_is_under_qualification(wheel) and wheel_is_current_release(
                wheel
            )
            native = wheel_is_native(wheel, system)
            host_ok = _record_matches_host(record, wheel)
            tags_ok = tags_describe_wheel(
                record.get("wheel_tags"), record.get("compatible_tags"), wheel
            )
        except ValueError:
            continue
        if subject and native and host_ok and tags_ok:
            trusted.append({**record, "qualified": True, "failed_oracles": []})
    return trusted


def merge_evidence_records(
    existing: list[Any], new_records: list[dict[str, Any]], host_system: str
) -> list[dict[str, Any]]:
    """Keep other platforms' trusted records and replace the host's own.

    Collecting macOS evidence on a workstation must not erase the committed
    Windows matrix, but a failed run on a system must not leave its old pass in
    place either -- so only records from *other* systems are retained.
    """
    retained = [
        record
        for record in _trusted_native_records(existing)
        if record["system"] != host_system
    ]
    order = {system: index for index, system in enumerate(DOCUMENTED_SYSTEMS)}
    return sorted(
        retained + new_records,
        key=lambda record: (
            order.get(str(record["system"]), len(order)),
            str(record["python_requested"]),
        ),
    )


def _read_evidence_records(path: Path) -> list[Any]:
    """Records from ``path``, or none when the file is missing or unreadable."""
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    records = payload.get("records") if isinstance(payload, dict) else None
    return records if isinstance(records, list) else []


def _matrix_status(verdict: str) -> str:
    """OPEN rows name #5684. Only a full native matrix may read QUALIFIED."""
    if verdict == QUALIFIED:
        return QUALIFIED
    text = verdict if verdict.startswith(OPEN) else f"{OPEN} - {verdict}"
    return f"{text} (issue #5684)"


def render_wheel_summary(
    linux_build: str,
    linux_qualify: str,
    evidence_path: Path | None = None,
) -> str:
    """Markdown wheel summary. Missing native wheels stay OPEN (#5684)."""
    path = NATIVE_WHEEL_EVIDENCE if evidence_path is None else evidence_path
    verdicts = platform_verdicts(_trusted_native_records(_read_evidence_records(path)))
    rows = [
        f"| Native Linux Python matrix | {linux_build} |",
        f"| Linux wheel qualification (clean install / smoke) | {linux_qualify} |",
    ]
    for system, label in _SUMMARY_ROWS:
        rows.append(f"| {label} | {_matrix_status(verdicts[system])} |")
    lines = [
        "## Maturin ai_backend Wheel Build",
        "",
        "| Platform | Status |",
        "|----------|--------|",
        *rows,
        "",
        "Missing Windows and macOS wheels stay OPEN until native evidence",
        "covers Python 3.10, 3.11, 3.12, and 3.13 on that platform (issue #5684).",
        "A green Linux result does not qualify those platforms.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Qualify ai_backend wheels on this native OS (#5684)"
    )
    parser.add_argument(
        "--render-summary",
        action="store_true",
        help="Print the wheel summary from committed evidence and exit",
    )
    parser.add_argument("--linux-build", default="skipped")
    parser.add_argument("--linux-qualify", default="skipped")
    parser.add_argument(
        "--evidence",
        default="",
        help="Evidence JSON for --render-summary (default: the committed path)",
    )
    parser.add_argument(
        "--python-versions",
        nargs="*",
        default=list(DOCUMENTED_PYTHONS),
        help="CPython versions to qualify (default: the documented matrix)",
    )
    parser.add_argument(
        "--outdir", default="dist/native-evidence", help="evidence directory"
    )
    parser.add_argument(
        "--retain-from",
        default=str(NATIVE_WHEEL_EVIDENCE),
        help=(
            "Evidence JSON whose other-platform records are kept "
            "(default: the committed crate evidence; pass '' to disable)"
        ),
    )
    parser.add_argument(
        "--require-platform",
        choices=DOCUMENTED_SYSTEMS,
        default="",
        help=(
            "Fail closed unless the host reports this platform before any "
            "build or evidence is written"
        ),
    )
    args = parser.parse_args(argv)
    if args.render_summary:
        evidence = Path(args.evidence) if args.evidence else None
        sys.stdout.write(
            render_wheel_summary(args.linux_build, args.linux_qualify, evidence)
        )
        return 0
    host_system = platform.system()
    if args.require_platform and host_system != args.require_platform:
        print(
            f"refusing to collect {args.require_platform} evidence on "
            f"{host_system}: native evidence must come from the platform it "
            "claims (issue #5684)",
            file=sys.stderr,
        )
        return 2
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    versions = [v for v in args.python_versions if v]

    records: list[dict[str, Any]] = []
    gaps: list[str] = []
    for version in versions:
        other = "3.12" if version == "3.13" else "3.13"
        record, version_gaps = qualify_interpreter(version, outdir, other_version=other)
        records += [record] if record else []
        gaps += version_gaps

    retained_source = Path(args.retain_from) if args.retain_from else None
    retained = (
        _read_evidence_records(retained_source) if retained_source is not None else []
    )
    records = merge_evidence_records(retained, records, host_system)
    verdicts = platform_verdicts(records)
    host = {
        "system": host_system,
        "machine": platform.machine(),
        "orchestrator_python": sys.executable,
    }
    payload = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "host": host,
        "requested_python_versions": versions,
        "retained_from": args.retain_from or None,
        "records": records,
        "gaps": gaps,
        "verdicts": verdicts,
    }
    (outdir / "native-wheel-evidence.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    for system, verdict in verdicts.items():
        print(f"{system}: {verdict}")
    for gap in gaps:
        print(f"GAP: {gap}", file=sys.stderr)
    here = host_system
    if verdicts.get(here) != QUALIFIED:
        print(f"{here} wheels remain OPEN (issue #5684)", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
