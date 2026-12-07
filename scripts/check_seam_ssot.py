#!/usr/bin/env python3
"""Consistency gate between the seam-rulings SSOT and the Tools divergence ledger.

UpstreamDrift's ``docs/shared_tools/seam_rulings.v1.json`` (seam epic
UpstreamDrift#9406) is the single source of truth for the owner's per-package
Tools/UD rulings. Tools copies each ruling into the ``ruling`` field of
``docs/shared/divergence_ledger.v1.json``, which is what the paired-PR gate in
``check_divergence_ledger.py`` reads. Nothing ever compared the copy with the
source, so they drifted: at Repository_Management#3193 Phase 0, 22 of the 45
ruled packages disagreed and one pair-required package (``realtime``) had no row
at all. The loosest case was ``package:sidekick`` -- ruled ``split`` upstream,
``tools-canonical`` here -- which exempted every Tools-side edit to a shared
module from the pair rule. The drift also made the pair rule theatre: Tools
#6275 cleared it for a ``src/shared/python/ai`` change by citing
UpstreamDrift#9432, an inventory PR merged two months earlier that carries no
such port (the gate never validates the number it is given).

Fix: a byte-identical copy of the SSOT is vendored at
``docs/shared/seam_rulings.v1.json`` and the ledger records its provenance
(``repo``/``path``/``commit``/``sha256``), so this check runs offline in CI and
cannot be quietly re-targeted. Four invariants are enforced, all fail-closed:

* the provenance block names the origin that was vendored, at a full 40-hex SHA;
* the vendored copy still hashes to the recorded ``sha256``;
* for every ruled package, the ledger's ``ruling`` equals the SSOT's, the ledger
  never exempts a path the SSOT still requires to be paired, and a package the
  SSOT requires to be paired has a ledger row whenever Tools actually carries
  that tree (an unledgered tree cannot be gated at all);
* a row the SSOT does not name (a leaf such as ``calc_backend/agent_api.py``) may
  not exempt a path inside a package the SSOT still pairs unless it proves that
  path has no UpstreamDrift copy, since the pair gate matches the longest path.

The ledger is deliberately left stricter than the SSOT where a row is not yet
marked ``ud-copy-deleted``: stricter costs a paired PR, looser loses one.

Modes::

    python -m scripts.check_seam_ssot --check   # CI: exit 1 on any drift
    python -m scripts.check_seam_ssot --sync    # rewrite drifted ruling lines

``--sync`` edits the ``ruling`` lines in place so the generated markdown and the
file's prettier compact arrays stay untouched; run
``python scripts/check_divergence_ledger.py --render`` afterwards. Standard
library only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath

from scripts import check_divergence_ledger as ledger

ROOT = Path(__file__).resolve().parents[1]
SSOT_PATH = ROOT / "docs" / "shared" / "seam_rulings.v1.json"
SCHEMA_VERSION = 1
#: ``ruling`` shares its vocabulary with the ledger; ``status`` does not, so only
#: the pair-rule outcome derived from it is compared (see ``pair_rule_applies``).
RULINGS = frozenset({"tools-canonical", "ud-canonical", "split", "deferred"})
STATUSES = frozenset({"pending-cleanup", "cleaned", "n/a"})
#: Repo-relative location of the vendored copy, quoted in CI output.
VENDORED_PATH = "docs/shared/seam_rulings.v1.json"
#: The provenance block must name this exact origin; a pin aimed at another repo,
#: path or local file makes the recorded ``sha256`` meaningless.
SSOT_REPO = "D-sorganization/UpstreamDrift"
SSOT_UPSTREAM_PATH = "docs/shared_tools/seam_rulings.v1.json"
#: Ledger rows mirror an SSOT package as ``package:<key>``; finer rows
#: (``launch_monitor/*.py``, ``package:ui/camera_controls``) are Tools-side.
MODULE_PREFIX = "package:"
SHARED_ROOT = "src/shared/python"
#: Counts that must stay zero before a row may claim its tree has no upstream copy.
SHARED_UPSTREAM_COUNTS = ("identical", "diverged", "ud_only", "overlap")
#: A 40-hex commit is the strongest absence proof the rows actually carry; an
#: issue/ADR citation (``ledger.RETIREMENT_CITATION``) is the weaker form.
ABSENCE_COMMIT = re.compile(r"(?<![0-9a-f])[0-9a-f]{40}(?![0-9a-f])")
_COMMIT = re.compile(r"^[0-9a-f]{40}$")

_MODULE_LINE = re.compile(r'^(\s*)"module": "(?P<module>[^"]*)",\s*$')
_RULING_LINE = re.compile(r'^(\s*)"ruling": "(?P<ruling>[^"]*)",\s*$')
#: ``notes`` is the last field of every row, so its line carries no comma.
_NOTES_LINE = re.compile(
    r'^(?P<indent>\s*)"notes": "(?P<notes>.*[^"])"(?P<tail>,?)\s*$'
)
#: The sentence the ledger used before the owner ruled; it is false once the
#: SSOT carries a ruling, and a stale note invites the next lane to re-defer.
_PENDING_CLAUSE = re.compile(r"[Oo]wner ruling(?: is)? pending(?: on the seam epic)?")
_SSOT_CLAUSE = "owner ruling recorded in the seam SSOT"


class SeamSsotError(ValueError):
    """Raised when the vendored seam-rulings document violates its contract."""


def load_ssot(path: Path = SSOT_PATH) -> dict[str, dict[str, object]]:
    """Return the SSOT ``rulings`` mapping after validating every entry."""
    document = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(document, dict):
        raise SeamSsotError("seam SSOT must be a JSON object")
    if document.get("schema_version") != SCHEMA_VERSION:
        raise SeamSsotError("seam SSOT schema_version is unsupported")
    entries = document.get("rulings")
    if not isinstance(entries, dict) or not entries:
        raise SeamSsotError("seam SSOT requires a non-empty rulings object")
    for key, entry in entries.items():
        if not isinstance(entry, dict):
            raise SeamSsotError(f"{key}: ruling entry must be an object")
        ruling = entry.get("ruling")
        if ruling not in RULINGS:
            raise SeamSsotError(f"{key}: ruling {ruling!r} is unsupported")
        status = entry.get("status")
        if status not in STATUSES:
            raise SeamSsotError(f"{key}: status {status!r} is unsupported")
        if not str(entry.get("rationale") or "").strip():
            raise SeamSsotError(f"{key}: every ruling needs a rationale")
    return entries


def ssot_sha256(path: Path = SSOT_PATH) -> str:
    """Hex sha256 of the vendored SSOT bytes, as recorded in the ledger."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pair_rule_applies(entry: Mapping[str, object]) -> bool:
    """True unless the owner released Tools from a paired UpstreamDrift PR."""
    return (
        str(entry["ruling"]) != "tools-canonical" and str(entry["status"]) != "cleaned"
    )


def _requires_pair(row: Mapping[str, object]) -> bool:
    """Reuse the gate's own exemption sets rather than restating them."""
    return not (
        row["ruling"] in ledger.EXEMPT_RULINGS
        or row["status"] in ledger.EXEMPT_STATUSES
    )


def governing_package(
    tools_path: str, entries: Mapping[str, Mapping[str, object]]
) -> str | None:
    """Return the deepest SSOT package whose tree covers ``tools_path``.

    The pair gate lets the longest ``tools_path`` win, so a leaf row is only as
    free as the package that really contains it.
    """
    trees = {key: f"{SHARED_ROOT}/{key}" for key in entries}
    covered = [key for key, tree in trees.items() if ledger._covers(tree, tools_path)]
    if not covered:
        return None
    return max(covered, key=len)


def _proves_absent_upstream(row: Mapping[str, object]) -> bool:
    """True when the row carries evidence that Tools holds the only copy."""
    inventory = row["inventory"]
    if row["ud_path"] is not None or not isinstance(inventory, Mapping):
        return False
    fields = (*SHARED_UPSTREAM_COUNTS, "tools_only")
    counts = {field: inventory.get(field) for field in fields}
    if any(not isinstance(v, int) or v < 0 for v in counts.values()):
        return False
    if any(counts[f] for f in SHARED_UPSTREAM_COUNTS) or not counts["tools_only"]:
        return False
    notes = str(row["notes"] or "")
    return bool(
        ABSENCE_COMMIT.search(notes) or ledger.RETIREMENT_CITATION.search(notes)
    )


def check_provenance(block: Mapping[str, object]) -> list[str]:
    """Require the provenance block to name the origin this check hashed."""
    findings: list[str] = []
    for field, expected in (
        ("repo", SSOT_REPO),
        ("path", SSOT_UPSTREAM_PATH),
        ("local_copy", VENDORED_PATH),
    ):
        value = block.get(field)
        if value != expected:
            findings.append(
                f"ssot.{field} {value!r} != {expected!r}; the sha256 is computed over "
                f"{VENDORED_PATH}, so a pin naming anything else proves nothing"
            )
    commit = str(block.get("commit") or "")
    if not _COMMIT.match(commit):
        findings.append(
            f"ssot.commit {commit!r} is not a full 40-hex commit, so the pin "
            "cannot be re-verified against upstream"
        )
    return findings


def check_carveouts(
    rows: Sequence[Mapping[str, object]],
    entries: Mapping[str, Mapping[str, object]],
) -> list[str]:
    """Flag rows the SSOT does not name that drop a paired tree from the gate.

    The main loop walks SSOT keys, so an invented module was never compared with
    the source of truth, and the pair gate lets the longest ``tools_path`` win:
    one extra ``tools-canonical`` row silently exempts a file the owner still
    requires to be paired. A carve-out survives only on proof that Tools holds the
    only copy -- what the live ``calc_backend/*`` rows already carry.

    That proof is about a file, so a row carved at a subtree is rejected even when
    its evidence holds, and ``ud-copy-deleted`` may not also name the copy it
    claims is gone.
    """
    ruled = {f"{MODULE_PREFIX}{key}" for key in entries}
    findings: list[str] = []
    for row in rows:
        module = str(row["module"])
        if module in ruled or _requires_pair(row):
            continue
        tools_path = str(row["tools_path"])
        key = governing_package(tools_path, entries)
        if key is None or not pair_rule_applies(entries[key]):
            continue
        entry = entries[key]
        if not PurePosixPath(tools_path).suffix:
            findings.append(
                f"{module}: {tools_path} names a subtree, not a file, so it releases "
                f"every file under a tree the seam SSOT rules {entry['ruling']}/"
                f"{entry['status']}; carve out the file the inventory counted"
            )
            continue
        if row["status"] in ledger.EXEMPT_STATUSES or _proves_absent_upstream(row):
            if row["ud_path"] is not None:
                findings.append(
                    f"{module}: status {row['status']!r} claims the UpstreamDrift copy "
                    f"is gone while ud_path {row['ud_path']!r} still names it, so it "
                    f"cannot release {tools_path} from {key}'s pair rule"
                )
            continue
        findings.append(
            f"{module}: ruling {row['ruling']!r} exempts {tools_path} from the "
            f"pair rule, but the seam SSOT rules {key} {entry['ruling']}/"
            f"{entry['status']}; a carve-out needs ud_path null, a tools_only "
            "inventory and an UpstreamDrift citation"
        )
    return findings


def check(
    ledger_document: Mapping[str, object],
    entries: Mapping[str, Mapping[str, object]],
    *,
    ssot_sha256: str,
    root: Path = ROOT,
) -> list[str]:
    """Return human-readable drift findings between the ledger and the SSOT."""
    block = ledger_document.get("ssot")
    if not isinstance(block, dict):
        return [
            "docs/shared/divergence_ledger.v1.json carries no ssot provenance "
            "block; the ledger must name the seam SSOT it was synced from"
        ]
    findings = check_provenance(block)
    recorded = str(block.get("sha256") or "")
    if recorded != ssot_sha256:
        findings.append(
            f"ssot.sha256 {recorded!r} != vendored copy {ssot_sha256!r}; refresh "
            f"{VENDORED_PATH} from UpstreamDrift or restore it, never edit it by hand"
        )
    ledger_rows = ledger.rows_of(dict(ledger_document))
    findings.extend(check_carveouts(ledger_rows, entries))
    rows = {str(row["module"]): row for row in ledger_rows}
    for key in sorted(entries):
        entry = entries[key]
        module = f"{MODULE_PREFIX}{key}"
        row = rows.get(module)
        if row is None:
            tools_path = f"{SHARED_ROOT}/{key}"
            if pair_rule_applies(entry) and (root / Path(tools_path)).exists():
                findings.append(
                    f"{module}: seam SSOT rules {entry['ruling']}/{entry['status']} "
                    "(paired PR required) but the ledger carries no row, so edits "
                    f"under {tools_path} pass the gate unchecked"
                )
            continue
        if row["ruling"] != entry["ruling"]:
            findings.append(
                f"{module}: ruling {row['ruling']!r} != seam SSOT {entry['ruling']!r}"
            )
        if entry["ruling"] != "deferred" and _PENDING_CLAUSE.search(str(row["notes"])):
            findings.append(
                f"{module}: the note still says the owner ruling is pending, but the "
                f"seam SSOT rules {entry['ruling']}"
            )
        if pair_rule_applies(entry) and not _requires_pair(row):
            findings.append(
                f"{module}: the ledger exempts this tree from the pair rule but "
                f"the seam SSOT rules {entry['ruling']}/{entry['status']}; sync the "
                "row or cite the owner decision that released the pair"
            )
    return findings


def _restored_clause(match: re.Match[str]) -> str:
    """Keep the sentence's original capitalisation when rewording the clause."""
    head = match.group(0)[0]
    return _SSOT_CLAUSE if head.islower() else head.upper() + _SSOT_CLAUSE[1:]


def _sync_line(
    line: str,
    key: str,
    entries: Mapping[str, Mapping[str, object]],
    changes: list[str],
) -> str:
    """Rewrite the governance lines of the row currently being visited."""
    module = f"{MODULE_PREFIX}{key}"
    ruling = _RULING_LINE.match(line)
    if ruling is not None:
        expected = str(entries[key]["ruling"])
        if ruling.group("ruling") != expected:
            changes.append(
                f"{module}: ruling {ruling.group('ruling')!r} -> {expected!r}"
            )
            return f'{ruling.group(1)}"ruling": "{expected}",'
        return line
    notes = _NOTES_LINE.match(line)
    if notes is not None and str(entries[key]["ruling"]) != "deferred":
        replaced = _PENDING_CLAUSE.sub(_restored_clause, notes.group("notes"))
        if replaced != notes.group("notes"):
            changes.append(f"{module}: notes record the SSOT ruling")
            return f'{notes.group("indent")}"notes": "{replaced}"{notes.group("tail")}'
    return line


def sync_ledger_text(
    text: str, entries: Mapping[str, Mapping[str, object]]
) -> tuple[str, list[str]]:
    """Rewrite ``ruling`` lines that drifted, leaving all other bytes alone."""
    lines: list[str] = []
    changes: list[str] = []
    current: str | None = None
    for line in text.split("\n"):
        module = _MODULE_LINE.match(line)
        if module:
            key = module.group("module").removeprefix(MODULE_PREFIX)
            current = key if key in entries else None
        elif current is not None:
            line = _sync_line(line, current, entries, changes)
        lines.append(line)
    return "\n".join(lines), changes


def _report(lines: Sequence[str]) -> None:
    for line in lines:
        sys.stdout.write(f"{line}\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Divergence ledger vs seam-rulings SSOT consistency"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="report drift, exit 1")
    mode.add_argument(
        "--sync", action="store_true", help="rewrite drifted ruling lines"
    )
    parser.add_argument("--ledger", type=Path, default=ledger.LEDGER_PATH)
    parser.add_argument("--ssot", type=Path, default=SSOT_PATH)
    parser.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    try:
        document = ledger.load_ledger(args.ledger)
        entries = load_ssot(args.ssot)
    except (ledger.LedgerError, SeamSsotError, OSError, ValueError) as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 1
    digest = ssot_sha256(args.ssot)
    if args.sync:
        text = args.ledger.read_text(encoding="utf-8").replace("\r\n", "\n")
        synced, changes = sync_ledger_text(text, entries)
        _report(changes)
        if changes:
            try:
                ledger.load_ledger_text(synced)
            except (ledger.LedgerError, ValueError) as exc:
                sys.stderr.write(
                    f"ERROR: refusing to write invalid ledger JSON: {exc}\n"
                )
                return 1
            args.ledger.write_text(synced, encoding="utf-8", newline="\n")
            _report(
                [f"synced {len(changes)} ruling(s) from {len(entries)} SSOT entries"]
            )
        else:
            _report([f"ledger already matches the seam SSOT ({len(entries)} entries)"])
        return 0
    findings = check(document, entries, ssot_sha256=digest, root=args.root)
    if findings:
        _report([f"MISMATCH: {line}" for line in findings])
        sys.stderr.write(
            f"ERROR: {len(findings)} divergence-ledger / seam-SSOT mismatch(es); "
            "run python -m scripts.check_seam_ssot --sync and re-render the ledger\n"
        )
        return 1
    _report(
        [
            f"seam ssot ok: {len(entries)} SSOT entries, "
            f"{len(ledger.rows_of(document))} ledger rows"
        ]
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
