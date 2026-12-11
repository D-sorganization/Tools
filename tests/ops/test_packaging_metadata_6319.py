"""Packaging metadata contract for the ``ud-tools`` distribution (#6319).

The distribution metadata is the public contract downstream repositories
install against. These tests pin the PEP 639 license expression, the
build-backend floor that supports it, and direct resolvability of every
console-script entry point to a physical module file under the declared
package roots (no reliance on import-alias meta finders at script launch).
"""

from __future__ import annotations

import ast
import re
import tomllib
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
PYPROJECT = REPO_ROOT / "pyproject.toml"


def _load_pyproject() -> dict:
    """Load and return the parsed root ``pyproject.toml``.

    Precondition: ``pyproject.toml`` exists at the repository root.
    """
    return tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))


def _setuptools_floor(build_requires: list[str]) -> tuple[int, ...]:
    """Return the minimum setuptools version named in the build requires.

    Args:
        build_requires: The ``build-system.requires`` entries.

    Returns:
        The parsed ``setuptools>=X.Y`` floor as a version tuple.
    """
    for entry in build_requires:
        match = re.match(r"setuptools>=(\d+(?:\.\d+)*)", entry.strip())
        if match:
            return tuple(int(part) for part in match.group(1).split("."))
    raise AssertionError("build-system.requires does not pin a setuptools floor")


def _resolve_module_file(module: str, roots: list[str]) -> Path | None:
    """Resolve a dotted module name to a file under a package root.

    Args:
        module: Dotted module path, e.g. ``shared.python.codemap.cli``.
        roots: Package-discovery roots declared in ``pyproject.toml``.

    Returns:
        The ``.py`` file or package ``__init__.py``, or ``None``.
    """
    parts = module.split(".")
    for root in roots:
        candidate = REPO_ROOT / root
        for part in parts:
            candidate = candidate / part
        module_file = candidate.with_suffix(".py")
        if module_file.is_file():
            return module_file
        init_file = candidate / "__init__.py"
        if init_file.is_file():
            return init_file
    return None


def _defines_name(module_file: Path, name: str) -> bool:
    """Return whether ``module_file`` defines or imports ``name``.

    Args:
        module_file: Python source file to inspect.
        name: Attribute the console script expects to call.

    Returns:
        ``True`` when a function, class, assignment, or import binds it.
    """
    tree = ast.parse(module_file.read_text(encoding="utf-8", errors="ignore"))
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == name:
                return True
        elif isinstance(node, ast.ImportFrom):
            if any(
                alias.asname or alias.name for alias in node.names if alias.name == name
            ):
                return True
        elif isinstance(node, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
                return True
    return False


def test_license_is_pep639_spdx_expression() -> None:
    """The license must be the SPDX string PEP 639 expects, not a table."""
    project = _load_pyproject()["project"]
    assert project["license"] == "MIT"
    classifiers = project.get("classifiers", [])
    assert not any(c.startswith("License ::") for c in classifiers)


def test_build_backend_supports_pep639() -> None:
    """The setuptools floor must be new enough to emit License-Expression."""
    requires = _load_pyproject()["build-system"]["requires"]
    assert _setuptools_floor(requires) >= (77,)


def test_project_metadata_keywords_and_python_classifier() -> None:
    """Discovery metadata must name keywords and the supported Python line."""
    project = _load_pyproject()["project"]
    keywords = project.get("keywords")
    assert isinstance(keywords, list) and keywords
    assert all(isinstance(word, str) and word for word in keywords)
    assert "Programming Language :: Python :: 3" in project.get("classifiers", [])


def test_readme_declared_by_metadata_exists() -> None:
    """The long-description file named in metadata must ship in the repo."""
    project = _load_pyproject()["project"]
    assert (REPO_ROOT / project["readme"]).is_file()


def test_console_scripts_resolve_to_physical_modules() -> None:
    """Every console script must resolve directly under a package root."""
    data = _load_pyproject()
    roots = data["tool"]["setuptools"]["packages"]["find"]["where"]
    scripts = data["project"]["scripts"]
    assert scripts
    for script_name, target in scripts.items():
        module, _, attr = target.partition(":")
        module_file = _resolve_module_file(module, roots)
        assert module_file is not None, f"{script_name}: {module} not under {roots}"
        assert _defines_name(module_file, attr), (
            f"{script_name}: no {attr} in {module_file}"
        )
