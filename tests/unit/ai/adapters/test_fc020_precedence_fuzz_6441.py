"""Failing-first (RED) precedence, conflict & fuzz suite for Tools#6441 (FC-020)."""

from __future__ import annotations

import ast
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from shared.python.ai.adapters.fc020_pr_precedence_6441 import (
    MAX_PR_NUMBER,
    PRBindingSource,
    PRPrecedenceContractError,
    resolve_pr_binding,
)

SRC_FILE = Path("src/shared/python/ai/adapters/fc020_pr_precedence_6441.py")


def test_precedence_matrix_explicit_sources_beat_branch_digits() -> None:
    res_text = resolve_pr_binding(
        branch_slug="feat-v2",
        free_text="branch feat-v2, merge PR #500",
    )
    assert res_text.pr_number == 500
    assert res_text.winning_source is PRBindingSource.FREE_TEXT
    assert res_text.ignored_branch_slug == "feat-v2"

    res_all_agree = resolve_pr_binding(
        cli_pr=500,
        env_pr="500",
        branch_slug="release-2026/fix-12",
        commit_trailers=("Closes #6441", "PR: #500"),
        free_text="deploy merge PR #500 (https://github.com/D-sorganization/Tools/pull/500)",
    )
    assert res_all_agree.pr_number == 500
    assert res_all_agree.winning_source is PRBindingSource.CLI_FLAG
    assert res_all_agree.consistent_sources == (
        PRBindingSource.CLI_FLAG,
        PRBindingSource.ENV_VAR,
        PRBindingSource.COMMIT_TRAILER,
        PRBindingSource.FREE_TEXT,
    )


def test_override_mode_orders_cli_over_env_over_trailer_over_text_over_pr_branch() -> (
    None
):
    res = resolve_pr_binding(
        cli_pr=504,
        env_pr="503",
        commit_trailers=("Pull-Request: #502",),
        free_text="merge PR #501",
        branch_slug="refs/pull/500/head",
        allow_higher_tier_override=True,
    )
    assert res.pr_number == 504
    assert res.winning_source is PRBindingSource.CLI_FLAG
    assert dict(res.overridden_sources) == {
        PRBindingSource.ENV_VAR: 503,
        PRBindingSource.COMMIT_TRAILER: 502,
        PRBindingSource.FREE_TEXT: 501,
        PRBindingSource.BRANCH_SLUG: 500,
    }


@pytest.mark.parametrize(
    "kwargs",
    [
        {"cli_pr": 500, "env_pr": "501"},
        {"env_pr": "500", "commit_trailers": ("PR: #501",)},
        {"commit_trailers": ("PR: #500",), "free_text": "merge PR #501"},
        {"free_text": "merge PR #500", "branch_slug": "pr-501"},
    ],
)
def test_conflicting_cross_source_bindings_fail_closed_by_default(
    kwargs: dict[str, object],
) -> None:
    with pytest.raises(PRPrecedenceContractError) as exc_info:
        resolve_pr_binding(**kwargs)
    assert exc_info.value.code == "CROSS_SOURCE_PR_CONFLICT"
    assert len(exc_info.value.conflicts) == 2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"free_text": "branch feat-v2, merge PR #500 and #501"},
        {"free_text": "PR #10 pull/20"},
        {"commit_trailers": ("PR: #500", "Pull-Request: #501")},
    ],
)
def test_ambiguous_intra_source_multi_number_refs_rejected(
    kwargs: dict[str, object],
) -> None:
    with pytest.raises(PRPrecedenceContractError) as exc_info:
        resolve_pr_binding(**kwargs)
    assert exc_info.value.code == "AMBIGUOUS_MULTI_PR_REF"


@pytest.mark.parametrize(
    ("kwargs", "expected_code"),
    [
        ({"cli_pr": True}, "INVALID_INPUT_TYPE"),
        ({"cli_pr": False}, "INVALID_INPUT_TYPE"),
        ({"cli_pr": float("nan")}, "INVALID_INPUT_TYPE"),
        ({"cli_pr": float("inf")}, "INVALID_INPUT_TYPE"),
        ({"cli_pr": float("-inf")}, "INVALID_INPUT_TYPE"),
        ({"cli_pr": 500.0}, "INVALID_INPUT_TYPE"),
        ({"commit_trailers": "PR: #500"}, "INVALID_INPUT_TYPE"),
        ({"cli_pr": 0}, "OUT_OF_RANGE_PR_NUMBER"),
        ({"cli_pr": -7}, "OUT_OF_RANGE_PR_NUMBER"),
        ({"cli_pr": MAX_PR_NUMBER + 1}, "OUT_OF_RANGE_PR_NUMBER"),
        ({"cli_pr": 10**400}, "OUT_OF_RANGE_PR_NUMBER"),
        ({"env_pr": "NaN"}, "OUT_OF_RANGE_PR_NUMBER"),
        ({"env_pr": "-Infinity"}, "OUT_OF_RANGE_PR_NUMBER"),
        ({"env_pr": "500.5"}, "OUT_OF_RANGE_PR_NUMBER"),
        ({"env_pr": "５００"}, "OUT_OF_RANGE_PR_NUMBER"),
        ({"free_text": "merge PR #٥٠٠"}, "OUT_OF_RANGE_PR_NUMBER"),
        ({"free_text": "merge PR #-5 (Closes #42)"}, "OUT_OF_RANGE_PR_NUMBER"),
        ({"branch_slug": "feat-v2\u200b", "cli_pr": 500}, "INVALID_UNICODE_TOKEN"),
        ({"branch_slug": "pr-\u202e500"}, "INVALID_UNICODE_TOKEN"),
        ({"env_pr": "50\u200d0"}, "INVALID_UNICODE_TOKEN"),
        ({"branch_slug": "   ", "env_pr": "\t\n"}, "NO_PR_REFERENCE"),
        (
            {"branch_slug": "feat-v2", "free_text": "Closes #6441 on issue #12"},
            "NO_PR_REFERENCE",
        ),
        ({"branch_slug": "feat/ümlaut-v9"}, "NO_PR_REFERENCE"),
    ],
)
def test_edge_cases_bool_nonfinite_unicode_bounds_and_branch_only(
    kwargs: dict[str, object], expected_code: str
) -> None:
    with pytest.raises(PRPrecedenceContractError) as exc_info:
        resolve_pr_binding(**kwargs)
    assert exc_info.value.code == expected_code


def test_cyclic_and_deeply_nested_payloads_guarded_without_recursion_error() -> None:
    cyclic: dict[str, object] = {"cli_pr": 500}
    cyclic["self"] = cyclic
    with pytest.raises(PRPrecedenceContractError) as exc_cycle:
        resolve_pr_binding(cyclic)
    assert exc_cycle.value.code == "CYCLIC_OR_DEEP_INPUT"

    deep: object = "PR: #500"
    for _ in range(25):
        deep = [deep]
    with pytest.raises(PRPrecedenceContractError) as exc_deep:
        resolve_pr_binding({"commit_trailers": deep})
    assert exc_deep.value.code == "CYCLIC_OR_DEEP_INPUT"


def test_deterministic_seeded_adversarial_fuzz_fixtures() -> None:
    rng = random.Random(64412026)
    branch_pool = (
        "",
        "   ",
        "feat-v2",
        "fix-999",
        "v3.14.15",
        "release/2026-12",
        "chore/ café-7",
    )
    malformed_tokens = ("0", "-1", "99999999999", "NaN", "inf", "12.3", "５０", "1_00")

    for _ in range(120):
        pr_num = rng.randint(1, MAX_PR_NUMBER)
        branch = rng.choice(branch_pool)
        text = f"on {branch}, merge PR #{pr_num} (Fixes #{rng.randint(1, 9000)})"
        resolved = resolve_pr_binding(branch_slug=branch, free_text=text)
        assert type(resolved.pr_number) is int
        assert resolved.pr_number == pr_num

        bad_tok = rng.choice(malformed_tokens)
        with pytest.raises(PRPrecedenceContractError) as exc_bad:
            resolve_pr_binding(
                branch_slug=branch, free_text=f"branch {branch}, merge PR #{bad_tok}"
            )
        assert exc_bad.value.code == "OUT_OF_RANGE_PR_NUMBER"


def test_ast_hygiene_and_python_dash_o_enforcement() -> None:
    tree = ast.parse(SRC_FILE.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        assert not isinstance(node, ast.Assert), "bare assert forbidden in src/"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "print", "print() forbidden in src/"

    probe = (
        "import sys; sys.path.insert(0, 'src')\n"
        "from shared.python.ai.adapters.fc020_pr_precedence_6441 import "
        "PRPrecedenceContractError, resolve_pr_binding\n"
        "try:\n"
        "    resolve_pr_binding(cli_pr=True)\n"
        "except PRPrecedenceContractError as e:\n"
        "    raise SystemExit(0 if e.code == 'INVALID_INPUT_TYPE' else 2)\n"
        "raise SystemExit(1)\n"
    )
    env = {**os.environ, "PYTHONPATH": "src"}
    assert (
        subprocess.run(
            [sys.executable, "-O", "-c", probe], check=False, env=env
        ).returncode
        == 0
    )
