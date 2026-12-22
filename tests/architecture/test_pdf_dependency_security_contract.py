"""Security floor contracts for the repository's PDF reader dependency."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.version import Version
from pypdf import PdfWriter

ROOT = Path(__file__).resolve().parents[2]
PDF_RENAMER_SOURCE = ROOT / "src" / "document_processing" / "pdf_renamer" / "src"
REQUIREMENT_FILES = (
    ROOT / "requirements.txt",
    ROOT / "src" / "document_processing" / "pdf_renamer" / "requirements.txt",
)

# CVE-2026-150312 is first patched in 7.2.0, which also carries the fixes for
# GHSA-5849-834g-hvw5, GHSA-cggf-277g-3q54 and GHSA-mfr5-77xh-9j7h (6.21.4).
SECURITY_PATCHED_PYPDF = "7.2.0"
REVIEWED_PYPDF_CEILING = "8.0.0"


def _pypdf_requirement(path: Path) -> Requirement:
    for line in path.read_text(encoding="utf-8").splitlines():
        declaration = line.split("#", maxsplit=1)[0].strip()
        if declaration.lower().startswith("pypdf"):
            requirement = Requirement(declaration)
            if requirement.name.lower() == "pypdf":
                return requirement
    raise AssertionError(f"No pypdf requirement found in {path}")


def _pypdf_lock_entries(lock_text: str) -> list[str]:
    """Return the pypdf requirement lines of a lock file.

    Args:
        lock_text: Raw contents of a pinned requirements lock.

    Returns:
        Every non-comment line whose requirement name starts with ``pypdf``.
    """
    entries: list[str] = []
    for line in lock_text.splitlines():
        entry = line.split("#", maxsplit=1)[0].strip()
        if entry.lower().startswith("pypdf"):
            entries.append(entry)
    return entries


def _locked_pypdf_version(entries: list[str]) -> Version:
    """Return the lock's single exact pypdf pin, enforcing the security floor.

    Args:
        entries: pypdf requirement lines collected from a lock file.

    Returns:
        The pinned version.

    Raises:
        AssertionError: If the lock does not carry exactly one ``pypdf==<version>``
            pin inside the reviewed, advisory-patched range.
    """
    assert len(entries) == 1, f"expected exactly one pypdf pin, found {entries}"
    name, operator, pinned_text = entries[0].partition("==")
    assert name.strip().lower() == "pypdf", f"not a pypdf pin: {entries[0]!r}"
    assert operator == "==", f"lock entry must pin one version: {entries[0]!r}"
    pinned = Version(pinned_text)
    assert pinned >= Version(SECURITY_PATCHED_PYPDF), (
        f"pypdf=={pinned} predates the advisory patch {SECURITY_PATCHED_PYPDF}"
    )
    assert pinned < Version(REVIEWED_PYPDF_CEILING), (
        f"pypdf=={pinned} is outside the reviewed major-release range"
    )
    return pinned


@pytest.mark.parametrize("path", REQUIREMENT_FILES, ids=("root", "pdf-renamer"))
def test_requirement_files_reject_affected_releases_and_accept_patch(
    path: Path,
) -> None:
    requirement = _pypdf_requirement(path)

    assert not requirement.specifier.contains("6.21.4")
    assert not requirement.specifier.contains("7.1.1")
    assert requirement.specifier.contains("7.2.0")


def test_root_requirement_retains_existing_next_major_upper_bound() -> None:
    requirement = _pypdf_requirement(ROOT / "requirements.txt")

    assert ">=7.2.0" in str(requirement.specifier)
    assert "<8.0.0" in str(requirement.specifier)


def test_standalone_requirement_keeps_its_existing_unbounded_upper_range() -> None:
    requirement = _pypdf_requirement(REQUIREMENT_FILES[1])

    assert str(requirement.specifier) == ">=7.2.0"


def test_reproducible_lock_pins_a_patched_pypdf_exactly() -> None:
    locked = _pypdf_lock_entries(
        (ROOT / "requirements-lock.txt").read_text(encoding="utf-8")
    )

    assert _locked_pypdf_version(locked) >= Version(SECURITY_PATCHED_PYPDF)


@pytest.mark.parametrize("vulnerable", ["6.21.4", "7.0.0", "7.1.1"])
def test_lock_guard_rejects_a_pin_below_the_advisory_patch(
    vulnerable: str,
) -> None:
    with pytest.raises(AssertionError):
        _locked_pypdf_version([f"pypdf=={vulnerable}"])


@pytest.mark.parametrize(
    "entries",
    (
        ["pypdf>=7.2.0"],
        ["pypdf~=7.2.0"],
        ["pypdf==7.2.0", "pypdf==7.2.1"],
        [],
        ["PyPDF2==3.0.1"],
    ),
)
def test_lock_guard_rejects_a_non_reproducible_requirement(
    entries: list[str],
) -> None:
    with pytest.raises(AssertionError):
        _locked_pypdf_version(entries)


def test_lock_guard_rejects_an_unreviewed_major_release() -> None:
    with pytest.raises(AssertionError):
        _locked_pypdf_version(["pypdf==8.0.0"])


def test_lock_guard_accepts_a_patched_exact_pin() -> None:
    assert _locked_pypdf_version(["pypdf==7.2.0"]) == Version(SECURITY_PATCHED_PYPDF)
    assert _locked_pypdf_version(["pypdf==7.3.0"]) > Version(SECURITY_PATCHED_PYPDF)


@pytest.mark.integration
@pytest.mark.parametrize("title", ["Patched PDF Metadata Contract", None])
def test_pdf_renamer_reads_real_pdf_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    title: str | None,
) -> None:
    monkeypatch.syspath_prepend(str(PDF_RENAMER_SOURCE))
    extractors = importlib.import_module("pdf_renamer.extractors")
    pdf_path = tmp_path / "metadata.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    if title is not None:
        writer.add_metadata({"/Title": title})
    with pdf_path.open("wb") as pdf_file:
        writer.write(pdf_file)

    result = extractors.title_from_metadata(pdf_path)

    assert result.title == title
    assert result.method == "metadata"
