"""Refuse to arm GitHub auto-merge on a pull request a reviewer has held back.

WHY THIS EXISTS
---------------
Fleet automation arms auto-merge using the repository owner's credentials, so
its arm is indistinguishable from a human's. That makes a reviewer's
``gh pr merge <n> --disable-auto`` unenforceable: the next automation pass just
re-arms it. Measured in ``Gasification_Model`` on 2026-08-14, every event
attributed to ``dieterolson`` (``type=User``, not a bot):

===== ================= ================= ======
PR    disarmed          re-armed          gap
===== ================= ================= ======
#4692 04:15:08Z         04:15:16Z         8s
#4710 04:15:39Z         04:15:45Z         6s
#4711 04:15:50Z         04:15:56Z         6s
#4709 03:38:35Z         04:02:09Z         24m
===== ================= ================= ======

PR #4709 is why this matters: it had auto-merge armed on a diff that DELETED 13
files present on ``main``. The reviewer's only remaining option was to close it.

Every fleet code path that arms auto-merge must go through :func:`arm_auto_merge`
rather than calling ``gh pr merge --auto`` directly. One seam, one policy.

This is the *arming* side of the fix. The enforcing side is the
``Merge-Hold-Guard.yml`` workflow deployed to each repo, which revokes arms this
module failed to prevent (for example, from an agent that shells out on its
own). Neither replaces the other: this one avoids the fight, the guard wins it.

Admission is not merely the absence of a hold (#6370). This module arms with the
same App token that could arm an unreviewed diff, so arming also demands positive
evidence: an ``APPROVED`` review pinned to the *exact* current head by a
GitHub-authenticated App account that is neither the PR author nor the owner's
personal account, no ``CHANGES_REQUESTED`` review there, and every check run on
that head green. The owner's standing rule is zero human review gates, so a human
approval neither admits a PR nor is needed for one. ``--allow-unreviewed`` waives
this predicate — and only this predicate — for generated automation PRs.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any
from urllib.parse import quote

logger = logging.getLogger(__name__)

#: Labels that mean "a human said no". Case-insensitive.
#: ``do-not-automate`` is the pre-existing fleet-wide convention
#: (shared_scripts/agent_identity.DO_NOT_AUTOMATE_LABEL); honouring it here
#: keeps one vocabulary rather than a parallel one.
HOLD_LABELS = frozenset({"do-not-merge", "blocked", "do-not-automate"})

#: Label that acknowledges an intentional deletion of tracked files.
DELETIONS_ACK_LABEL = "deletions-acknowledged"

#: Body opt-out, for repos where the reviewer cannot apply labels.
DELETIONS_ACK_BODY = "deletions-acknowledged:"

#: Fleet lane PRs declare a deliberate block in the body (see lane-prs.md).
_BLOCKED_SECTION = re.compile(r"^#{0,3}\s*Blocked:\s*", re.MULTILINE | re.IGNORECASE)

#: Substring of the 403 body Claude Code cloud sessions get for any GraphQL call
#: (which ``gh pr merge --auto`` uses). Only this message selects the REST route.
GRAPHQL_BLOCKED_MARKER = "GitHub GraphQL is not available from Claude Code sessions"

#: Login suffix GitHub appends to App accounts. Checked together with the
#: account ``type``: either alone is a claim, both agreeing is evidence (#6370).
BOT_LOGIN_SUFFIX = "[bot]"

#: ``user.type`` values GitHub reports. Anything else leaves the reviewer's kind
#: unestablished, which cannot carry an approval.
KNOWN_ACCOUNT_TYPES = frozenset({"bot", "user", "anonymous"})

#: Compared on the bare login (suffix stripped) so ``dieterolson[bot]`` cannot
#: imitate an agent. The owner's standing rule is zero human review gates, so a
#: human approval — the owner's included — admits nothing (#6370).
OWNER_ACCOUNT = "dieterolson"

#: Check-run conclusions that count as green on the exact head (#6370).
CI_GREEN_CONCLUSIONS = frozenset({"success", "skipped"})

#: ``state<TAB>login<TAB>account type<TAB>commit id`` per review. Built from
#: scalars because ``gh api --jq`` over ``--paginate`` prints one JSON document
#: per page, which a page of objects would spread over several lines.
_REVIEW_JQ = (
    '.[] | "\\(.state // "")\\t\\(.user.login // "")\\t'
    '\\(.user.type // "")\\t\\(.commit_id // "")"'
)
_CHECK_RUN_JQ = '.check_runs[] | "\\(.status)\\t\\(.conclusion // "")"'

#: Injected in tests so the whole module runs hermetically — no gh, no network.
CommandRunner = Callable[[Sequence[str]], "subprocess.CompletedProcess[str]"]


#: GOV-1 (#1917): token prefixes. An App installation token (``ghs_``) acts as
#: the agent's bot identity; the others act as the owner's user account. Owner
#: decision 2026-10-10: the owner's personal token is an approved identity, so
#: it is accepted silently. ``--require-app-token`` stays available as opt-in.
APP_TOKEN_PREFIXES = ("ghs_",)
USER_TOKEN_PREFIXES = ("ghp_", "github_pat_", "gho_", "ghu_")

#: Environment variables gh consults, in gh's own precedence order.
TOKEN_ENV_VARS = ("GH_TOKEN", "GITHUB_TOKEN")

#: Exit code when ``--require-app-token`` refuses a non-App token.
EXIT_IDENTITY_REFUSED = 2

#: Exit code when an unverified REST arm could not be revoked (auto-merge may
#: still be ON). Distinct from 1 ("held / not armed") so automation can alert.
EXIT_ARM_MAY_BE_ON = 3


def _default_runner(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
    """Run ``cmd`` and capture output. Resolved via PATH so Windows finds gh.exe."""
    exe = shutil.which(cmd[0]) or cmd[0]
    return subprocess.run(
        [exe, *cmd[1:]],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def classify_token(token: str) -> str:
    """Classify a GitHub token by prefix without ever returning its value.

    Precondition: ``token`` is a ``str`` (empty means no token).
    Postcondition: returns one of ``"app"``, ``"user"``, ``"unknown"``, ``"none"``.
    """
    if not isinstance(token, str):
        raise TypeError("token must be a str")
    value = token.strip()
    if not value:
        return "none"
    if value.startswith(APP_TOKEN_PREFIXES):
        return "app"
    if value.startswith(USER_TOKEN_PREFIXES):
        return "user"
    return "unknown"


def active_token_kind(
    env: Mapping[str, str] | None = None, *, runner: CommandRunner = _default_runner
) -> str:
    """Return the kind of token gh will use: env vars first, then ``gh auth token``.

    The token value stays local to this function; only its kind is returned.
    """
    source = os.environ if env is None else env
    for var in TOKEN_ENV_VARS:
        if source.get(var, "").strip():
            return classify_token(source[var])
    try:
        proc = runner(["gh", "auth", "token"])
    except OSError:
        return "none"
    if proc.returncode != 0:
        return "none"
    return classify_token(proc.stdout or "")


_IDENTITY_WARNINGS = {
    "unknown": (
        "GOV-1: the active GitHub token type is unrecognised; cannot confirm it "
        "is a GitHub App installation token (ghs_) (#1917)."
    ),
    "none": (
        "GOV-1: no GitHub token found (GH_TOKEN, GITHUB_TOKEN or gh auth); "
        "cannot confirm a GitHub App identity (#1917)."
    ),
}


def check_token_identity(
    *,
    require_app_token: bool,
    env: Mapping[str, str] | None = None,
    runner: CommandRunner = _default_runner,
) -> bool:
    """Check the active token; personal tokens are owner-approved (GOV-1).

    App and personal/user tokens pass silently unless ``require_app_token`` is
    set, in which case only an App token passes. An unrecognised or missing
    token logs an advisory warning. Returns ``False`` only when
    ``require_app_token`` is set and the token is not an App token.
    The token itself is never logged.
    """
    kind = active_token_kind(env, runner=runner)
    if kind == "app":
        return True
    if kind == "user":
        if require_app_token:
            logger.warning(
                "WARNING: GOV-1: --require-app-token set but the active token is "
                "a personal/user token, not a GitHub App token (ghs_) (#1917)."
            )
            return False
        logger.debug("GOV-1: personal/user token in use (owner-approved).")
        return True
    logger.warning("WARNING: %s", _IDENTITY_WARNINGS[kind])
    return not require_app_token


@dataclass(frozen=True)
class HoldVerdict:
    """Why a pull request may not have auto-merge armed."""

    held: bool
    reasons: tuple[str, ...] = ()
    #: Populated on evaluation failure. A verdict that could not be computed is
    #: treated as HELD, so a broken token or a rate limit never opens the gate.
    error: str | None = None
    #: Head SHA the verdict was computed against; a direct merge is pinned to it.
    head_sha: str = ""
    #: Base branch and GraphQL node id of the PR, for queue-aware fallbacks.
    base_ref: str = ""
    node_id: str = ""
    #: Head branch name, and whether it lives in the base repo (a fork's branch
    #: must never be deleted via the base repo's refs).
    head_ref: str = ""
    head_in_base_repo: bool = False
    #: Why the PR was never admitted in the first place (#6370): missing
    #: independent review evidence, kept apart from ``reasons`` so a reviewer
    #: hold stays reportable as a hold.
    admission: tuple[str, ...] = ()

    def describe(self) -> str:
        if not self.held:
            return "no hold in effect"
        return "; ".join(self.reasons + self.admission) or "unknown hold"


@dataclass(frozen=True)
class ArmResult:
    """Outcome of an :func:`arm_auto_merge` call."""

    armed: bool
    verdict: HoldVerdict
    detail: str = ""
    #: True only when an unverified REST arm could not be revoked: GitHub may
    #: still auto-merge the PR. Callers must surface this loudly.
    auto_merge_may_be_on: bool = False
    #: True only when the PR was already clean, arming was refused, and the
    #: guard merged it directly (#1968) and verified ``merged`` is true.
    merged: bool = False

    def reason(self) -> str:
        """Why the PR is not armed: ``detail`` when set, else the hold verdict."""
        return self.detail or self.verdict.describe()


@dataclass
class _PullRequest:
    number: int
    draft: bool
    labels: list[str] = field(default_factory=list)
    body: str = ""
    head_sha: str = ""
    author_login: str = ""


def _gh_json(runner: CommandRunner, args: Sequence[str]) -> object:
    proc = runner(["gh", *args])
    if proc.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args)} failed: {proc.stderr.strip()}")
    text = proc.stdout.strip()
    return json.loads(text) if text else None


def _gh_lines(runner: CommandRunner, args: Sequence[str]) -> list[str]:
    proc = runner(["gh", *args])
    if proc.returncode != 0:
        raise RuntimeError(f"gh {' '.join(args)} failed: {proc.stderr.strip()}")
    return [line for line in proc.stdout.splitlines() if line.strip()]


def _head_arrival(runner: CommandRunner, repo: str, pr: int, sha: str) -> str:
    """Return the GitHub-side time ``sha`` became the head of ``repo#pr``, or ``""``.

    Pre: ``sha`` is the head commit SHA of pull request ``pr`` in ``repo``.
    Post: an ISO-8601 UTC timestamp assigned by GitHub, or the empty string
    when none can be established.

    Why not the commit's ``committer.date``: the contributor writes it, so a
    future-dated commit would postdate any reviewer disarm and let automation
    re-arm at once. The earliest ``created_at`` among the check suites for the
    SHA is set by GitHub when the push lands and cannot be forged. (The PR
    timeline's ``committed`` events carry the same author-controlled date, and
    ``head_ref_force_pushed`` covers only force-pushes.) A later suite for the
    same SHA never moves the minimum.

    The suite time is when the SHA *first* got checks, which predates the PR if
    a branch is reset or force-pushed to a SHA seen elsewhere. So the result is
    ``max(earliest suite, latest head_ref_force_pushed event)``. If the timeline
    call fails the suite time alone is used: that can only over-hold, never
    re-arm early.
    """
    if not sha:
        return ""
    lines = _gh_lines(
        runner,
        [
            "api",
            f"repos/{repo}/commits/{sha}/check-suites?per_page=100",
            "--paginate",
            "--jq",
            ".check_suites[].created_at",
        ],
    )
    if not lines:
        return ""
    arrived = min(lines)
    try:
        pushes = _gh_lines(
            runner,
            [
                "api",
                f"repos/{repo}/issues/{pr}/timeline?per_page=100",
                "--paginate",
                "--jq",
                '.[] | select(.event == "head_ref_force_pushed") | .created_at',
            ],
        )
    except RuntimeError:
        return arrived
    return max([arrived, *pushes])


def _obj(value: object) -> dict[str, Any]:
    """``value`` if it is a JSON object, else ``{}``: a malformed payload field
    reads as absent rather than raising past the fail-closed handler."""
    return value if isinstance(value, dict) else {}


def _pull_from(raw: dict[str, Any], pr: int) -> _PullRequest:
    """Project the REST pull-request payload onto the fields the hold reads."""
    labels = raw.get("labels") or []
    return _PullRequest(
        number=pr,
        draft=bool(raw.get("draft")),
        labels=[str(_obj(item).get("name", "")) for item in labels],
        body=str(raw.get("body") or ""),
        head_sha=str(_obj(raw.get("head")).get("sha") or ""),
        author_login=str(_obj(raw.get("user")).get("login") or ""),
    )


# GitHub emits ``auto_merge_disabled`` itself when a PR is closed, stamped with
# the closing account. The REST timeline carries no ``reason`` on that event
# (Gasification_Model#5344), so a disarm within this many seconds of a ``closed``
# event is the close's side effect, not a reviewer decision.
_CLOSE_DISARM_WINDOW_SECONDS = 5

_DISARM_TIMELINE_JQ = (
    '.[] | select(.event == "auto_merge_disabled" or .event == "closed") '
    '| select(.event == "closed" or (.actor.type // "User") != "Bot") '
    '| "\\(.created_at)\\t\\(.event)"'
)


def _seconds(stamp: str) -> float:
    """Epoch seconds of an ISO-8601 UTC timestamp such as ``2026-10-14T12:57:15Z``."""
    return datetime.fromisoformat(stamp.replace("Z", "+00:00")).timestamp()


def _disarm_events(run: CommandRunner, repo: str, pr: int) -> dict[str, list[str]]:
    """Timeline timestamps by event (non-bot disarms, any ``closed``).

    Post: keys ``auto_merge_disabled`` and ``closed``. Bot actors are excluded
    from disarms so the Merge-Hold-Guard workflow's own revocations never read
    as a human decision. A later re-arm is deliberately NOT read: owner-token
    agents re-arm within seconds of any disarm, so it cannot cancel a hold.
    Raises ``RuntimeError`` if the timeline is unreadable.
    """
    events: dict[str, list[str]] = {"auto_merge_disabled": [], "closed": []}
    lines = _gh_lines(
        run,
        [
            "api",
            f"repos/{repo}/issues/{pr}/timeline?per_page=100",
            "--paginate",
            "--jq",
            _DISARM_TIMELINE_JQ,
        ],
    )
    for line in lines:
        stamp, _, event = line.partition("\t")
        if event in events:
            events[event].append(stamp)
    return events


def _is_close_side_effect(disarm: str, closes: Sequence[str]) -> bool:
    """True when ``disarm`` is GitHub's automatic disarm of a PR close."""
    return any(
        0 <= _seconds(disarm) - _seconds(close) <= _CLOSE_DISARM_WINDOW_SECONDS
        for close in closes
    )


def _latest_reviewer_disarm(events: Mapping[str, Sequence[str]]) -> str:
    """Latest disarm that is not the side effect of a PR close, or ``""``."""
    disarms = [
        stamp
        for stamp in events["auto_merge_disabled"]
        if not _is_close_side_effect(stamp, events["closed"])
    ]
    return max(disarms) if disarms else ""


def _disarm_reasons(run: CommandRunner, repo: str, pr: int, sha: str) -> list[str]:
    """Signal 3: a non-bot account disarmed auto-merge since the head arrived.

    A disarm that is only the side effect of closing the PR is ignored; a
    later re-arm does not supersede one (a new push does, via the head
    arrival time). Raises ``RuntimeError`` if unreadable.
    """
    last_disarm = _latest_reviewer_disarm(_disarm_events(run, repo, pr))
    if not last_disarm:
        return []
    arrived = _head_arrival(run, repo, pr, sha)
    if not arrived:
        return [
            f"a reviewer disabled auto-merge at {last_disarm} and the "
            "server-side arrival time of the head commit is unknown"
        ]
    if last_disarm > arrived:
        return [
            f"a reviewer disabled auto-merge at {last_disarm}, after the "
            f"head commit arrived ({arrived}) — no push has superseded it"
        ]
    return []


def _deletion_reasons(
    run: CommandRunner, repo: str, pr: int, pull: _PullRequest
) -> list[str]:
    """Signal 4: the diff deletes tracked files with no acknowledgement."""
    removed = _gh_lines(
        run,
        [
            "api",
            f"repos/{repo}/pulls/{pr}/files?per_page=100",
            "--paginate",
            "--jq",
            '.[] | select(.status == "removed") | .filename',
        ],
    )
    lowered = {label.lower() for label in pull.labels}
    if not removed or _deletions_acknowledged(lowered, pull.body):
        return []
    sample = ", ".join(removed[:5])
    more = f" (+{len(removed) - 5} more)" if len(removed) > 5 else ""
    return [
        f"diff deletes {len(removed)} tracked file(s) with no "
        f"acknowledgement: {sample}{more}"
    ]


#: GitHub review states the admission gate reads (#6370).
APPROVED_STATE = "APPROVED"
CHANGES_REQUESTED_STATE = "CHANGES_REQUESTED"


@dataclass(frozen=True)
class _Review:
    """One review as GitHub reported it, reduced to what admission needs."""

    state: str
    login: str
    account_type: str
    commit_id: str

    @property
    def approved(self) -> bool:
        return self.state.upper() == APPROVED_STATE

    @property
    def blocked(self) -> bool:
        return self.state.upper() == CHANGES_REQUESTED_STATE


def _reviews_at(run: CommandRunner, repo: str, pr: int) -> list[_Review]:
    """Every review GitHub recorded for ``repo#pr``. Raises if unreadable.

    A line with fewer than four TAB fields means the payload is not what the
    gate was promised, so ``_Review`` raises and admission fails closed.
    """
    args = [
        "api",
        f"repos/{repo}/pulls/{pr}/reviews?per_page=100",
        "--paginate",
        "--jq",
        _REVIEW_JQ,
    ]
    return [
        _Review(*[part.strip() for part in line.split("\t", 3)])
        for line in _gh_lines(run, args)
    ]


def _bare_login(login: str) -> str:
    """``login`` lower-cased with any ``[bot]`` suffix removed."""
    return login.strip().lower().removesuffix(BOT_LOGIN_SUFFIX)


def _identity_reason(review: _Review) -> str:
    """Return "" when GitHub authenticated the author as a bot account.

    Fails closed: a missing login, an unreported account type, and a login that
    contradicts its own type are refusals, not guesses.
    """
    if not review.login:
        return "a review carries no login, so its author cannot be established"
    kind = review.account_type.lower()
    if kind not in KNOWN_ACCOUNT_TYPES:
        return (
            f"GitHub reports no known account type for reviewer "
            f"{review.login!r} ({review.account_type!r})"
        )
    if (kind == "bot") != review.login.lower().endswith(BOT_LOGIN_SUFFIX):
        return (
            f"the reviewer identity {review.login!r} contradicts its account "
            f"type {review.account_type!r}"
        )
    if kind != "bot":
        return f"the reviewer {review.login!r} is a human account, not an agent"
    return ""


def _approval_rejection(review: _Review, author_login: str) -> str:
    """Why this approval may not admit an arm; "" when it may."""
    if _bare_login(review.login) == OWNER_ACCOUNT:
        return (
            f"the reviewer {review.login!r} is the owner's personal account, "
            "which cannot stand in for an independent agent review"
        )
    reason = _identity_reason(review)
    if reason:
        return reason
    if review.login.lower() == author_login.strip().lower():
        return (
            f"the reviewer {review.login!r} is the PR author, so the review "
            "is not independent"
        )
    return ""


def _missing_approval_reason(reviews: Sequence[_Review], head_sha: str) -> str:
    """Tell "no approval anywhere" from "approval on a superseded commit"."""
    pinned = next((r.commit_id for r in reviews if r.approved and r.commit_id), "")
    if pinned:
        return (
            f"the approval on record is pinned to {pinned}, not the current "
            f"head {head_sha}"
        )
    return f"no independent agent review of the current head {head_sha} is on record"


def _review_reasons(
    reviews: Sequence[_Review], head_sha: str, author_login: str
) -> list[str]:
    """Signal 6a: an independent agent approval pinned to exactly ``head_sha``."""
    exact = [r for r in reviews if r.commit_id.lower() == head_sha.lower()]
    blocker = next((r for r in exact if r.blocked), None)
    if blocker is not None:
        return [f"{blocker.login or 'A reviewer'} requested changes at the head"]
    approvals = [r for r in exact if r.approved]
    if not approvals:
        return [_missing_approval_reason(reviews, head_sha)]
    rejections = [_approval_rejection(r, author_login) for r in approvals]
    if any(not why for why in rejections):
        return []
    return [why for why in rejections if why]


def _ci_reasons(run: CommandRunner, repo: str, sha: str) -> list[str]:
    """Signal 6b: every check run on ``sha`` completed green (#6370)."""
    args = [
        "api",
        f"repos/{repo}/commits/{sha}/check-runs?per_page=100",
        "--paginate",
        "--jq",
        _CHECK_RUN_JQ,
    ]
    try:
        lines = _gh_lines(run, args)
    except (RuntimeError, OSError):
        return [f"check runs on the current head {sha} are unreadable"]
    if not lines:
        return [f"no check runs are reported for the current head {sha}"]
    not_green: list[str] = []
    for status, _, conclusion in (line.partition("\t") for line in lines):
        if status.strip().lower() != "completed":
            not_green.append(status.strip() or "unknown")
        elif conclusion.strip().lower() not in CI_GREEN_CONCLUSIONS:
            not_green.append(conclusion.strip() or "none")
    if not_green:
        shown = ", ".join(sorted(set(not_green)))
        return [f"CI is not green on the current head {sha} ({shown})"]
    return []


def _admission_reasons(
    run: CommandRunner, repo: str, pr: int, pull: _PullRequest
) -> list[str]:
    """Signal 6 (#6370): positive evidence that the exact head was reviewed.

    Never raises: unreadable evidence is itself a refusal, so a rate limit or a
    partial payload cannot open the gate.
    """
    if not pull.head_sha:
        return ["the current head SHA is unknown, so no review can be pinned to it"]
    reasons: list[str] = []
    try:
        reviews = _reviews_at(run, repo, pr)
    except (RuntimeError, OSError, TypeError, ValueError):
        reasons.append("pull request reviews are unreadable")
    else:
        reasons += _review_reasons(reviews, pull.head_sha, pull.author_login)
    reasons += _ci_reasons(run, repo, pull.head_sha)
    return reasons


def _verdict_from(
    raw: dict[str, Any],
    pull: _PullRequest,
    reasons: list[str],
    admission: Sequence[str] = (),
) -> HoldVerdict:
    """Build the verdict, carrying the PR facts later merge steps pin to."""
    head, base = _obj(raw.get("head")), _obj(raw.get("base"))
    head_repo = str(_obj(head.get("repo")).get("full_name") or "").lower()
    base_repo = str(_obj(base.get("repo")).get("full_name") or "").lower()
    return HoldVerdict(
        bool(reasons or admission),
        tuple(reasons),
        head_sha=pull.head_sha,
        base_ref=str(base.get("ref") or ""),
        node_id=str(raw.get("node_id") or ""),
        head_ref=str(head.get("ref") or ""),
        head_in_base_repo=bool(head_repo) and head_repo == base_repo,
        admission=tuple(admission),
    )


def evaluate_hold(
    repo: str,
    pr: int,
    *,
    runner: CommandRunner | None = None,
    require_agent_review: bool = True,
) -> HoldVerdict:
    """Decide whether ``repo#pr`` may have auto-merge armed at all.

    ``repo`` is ``owner/name``. Signals mirror ``Merge-Hold-Guard.yml`` exactly,
    so the arming side and the enforcing side never disagree:

    1. a ``do-not-merge`` or ``blocked`` label
    2. a ``Blocked:`` section in the PR body (ready PR with explicit block)
    3. draft state
    4. auto-merge disabled by a non-bot account more recently than the head
       commit — a reviewer said no and nobody has pushed since
    5. the diff deletes tracked files with no acknowledgement

    Signal 6 (#6370) is not a hold but absent admission: no independent agent
    approval on the exact head, or no green CI on it. ``require_agent_review``
    waives signal 6 only, for generated PRs that have no reviewer of their own.

    Fails closed: any error computing the verdict returns ``held=True``.
    """
    run = runner or _default_runner
    try:
        raw = _gh_json(run, ["api", f"repos/{repo}/pulls/{pr}"])
        if not isinstance(raw, dict):
            return HoldVerdict(True, (), error=f"unreadable PR {repo}#{pr}")
        pull = _pull_from(raw, pr)
        lowered = {label.lower() for label in pull.labels}
        reasons = [f"`{label}` label" for label in sorted(lowered & HOLD_LABELS)]
        if pull.draft:
            reasons.append("PR is a draft (mark ready first)")
        if _BLOCKED_SECTION.search(pull.body):
            reasons.append("PR body contains a `Blocked:` section")
        reasons += _disarm_reasons(run, repo, pr, pull.head_sha)
        reasons += _deletion_reasons(run, repo, pr, pull)
        admission = (
            _admission_reasons(run, repo, pr, pull) if require_agent_review else ()
        )
    except (RuntimeError, json.JSONDecodeError, OSError) as exc:
        # Fail closed. An unknown state is not a licence to arm.
        return HoldVerdict(True, (), error=str(exc))
    return _verdict_from(raw, pull, reasons, admission)


def _deletions_acknowledged(lowered_labels: set[str], body: str) -> bool:
    if DELETIONS_ACK_LABEL in lowered_labels:
        return True
    for line in body.splitlines():
        stripped = line.strip().lower()
        if stripped.startswith(DELETIONS_ACK_BODY):
            value = stripped[len(DELETIONS_ACK_BODY) :].strip()
            if value in {"yes", "true"}:
                return True
    return False


def _stored_merge_method(repo: str, pr: int, run: CommandRunner) -> str:
    """Return the auto-merge method GitHub actually stored on ``repo#pr``.

    Used after the REST fallback, whose route may not honour the requested
    method (Codex review on #1937). Returns "" when it cannot be read.
    """
    proc = run(
        ["gh", "api", f"repos/{repo}/pulls/{pr}", "--jq", ".auto_merge.merge_method"]
    )
    return proc.stdout.strip().lower() if proc.returncode == 0 else ""


def _put_body_merge_method(body: str) -> str | None:
    """Return the merge method the REST arm PUT reports it stored (#2001).

    The PUT response (``{"enabled": true, "merge_method": "squash"}``) is
    authoritative and, unlike a later read of the PR, is not blanked when the
    arm enqueues an already-green PR. Returns "" when the body reports the arm
    disabled (forcing a mismatch, so the arm is revoked), and ``None`` when the
    body is not that JSON object, in which case the caller reads the PR.
    """
    try:
        data = json.loads(body)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, dict) or "merge_method" not in data:
        return None
    if data.get("enabled") is not True:
        return ""
    return str(data["merge_method"]).strip().lower()


def _revoke_rest_arm(repo: str, pr: int, run: CommandRunner) -> tuple[str, bool]:
    """Undo a REST arm whose stored method could not be confirmed.

    The PUT already succeeded, so GitHub may still auto-merge the PR with the
    wrong strategy. Returns a message for ``ArmResult.detail``; a failed DELETE
    is reported loudly because auto-merge may then still be on. The second item
    is True in exactly that case.
    """
    proc = run(["gh", "api", "-X", "DELETE", f"repos/{repo}/pulls/{pr}/ccr/auto_merge"])
    if proc.returncode == 0:
        logger.warning("Revoked unverified REST auto-merge arm on %s#%s.", repo, pr)
        return "auto-merge revoked", False
    err = proc.stderr.strip() or proc.stdout.strip()
    logger.error("Could not revoke REST auto-merge arm on %s#%s: %s", repo, pr, err)
    return (
        f"revoke FAILED ({err}); auto-merge may still be ON and needs manual disarm",
        True,
    )


#: Substring of the 422 GitHub returns when arming a PR that is already mergeable.
CLEAN_STATUS_MARKER = "clean status"


ENQUEUE_MUTATION = (
    "mutation($id: ID!, $oid: GitObjectID!) { enqueuePullRequest(input: "
    "{pullRequestId: $id, expectedHeadOid: $oid}) { mergeQueueEntry { id } } }"
)


def _base_has_merge_queue(repo: str, base: str, run: CommandRunner) -> bool:
    """True if ``base`` carries a ``merge_queue`` rule. Fails closed: any error
    (or an empty base) reads as "queue present"."""
    if not base:
        return True
    try:
        # Paginated: a rule list longer than one page must not hide the queue.
        # Any failure on any page raises, so "no queue" needs every page.
        types = _gh_lines(
            run,
            [
                "api",
                f"repos/{repo}/rules/branches/{base}?per_page=100",
                "--paginate",
                "--jq",
                ".[].type",
            ],
        )
    except (RuntimeError, OSError):
        return True
    return "merge_queue" in {t.strip() for t in types}


def _enqueue_clean_pr(
    repo: str, pr: int, strategy: str, verdict: HoldVerdict, run: CommandRunner
) -> ArmResult:
    """Enqueue an already-clean PR on a merge-queue base via one GraphQL call.

    Never falls back to ``PUT /merge``: that route cannot honour a merge queue.
    """
    hint = (
        f"PR is already clean and the base uses a merge queue; enqueue it with "
        f"`gh pr merge {pr} --repo {repo} --{strategy}` (without any admin bypass)"
    )
    if not (verdict.node_id and verdict.head_sha):
        return ArmResult(False, verdict, hint)
    proc = run(
        [
            "gh",
            "api",
            "graphql",
            "-f",
            f"query={ENQUEUE_MUTATION}",
            "-f",
            f"id={verdict.node_id}",
            "-f",
            f"oid={verdict.head_sha}",
        ]
    )
    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip()
        logger.warning("Enqueue of clean %s#%s failed: %s", repo, pr, err)
        return ArmResult(False, verdict, f"{hint} (enqueue failed: {err})")
    logger.info("Enqueued clean %s#%s in the merge queue.", repo, pr)
    return ArmResult(True, verdict, "enqueued in merge queue (PR was already clean)")


def _merge_clean_pr(
    repo: str,
    pr: int,
    strategy: str,
    sha: str,
    verdict: HoldVerdict,
    run: CommandRunner,
    delete_branch: bool = False,
) -> ArmResult:
    """Merge an already-clean ``repo#pr`` directly, pinned to the verified head.

    Pre: arming was refused with the clean-status 422 and ``verdict`` is
    not-held. Post: exactly one ``PUT .../merge`` (never an admin merge, never
    retried) with ``sha`` so a newer push is not merged; reported as merged only
    if a follow-up read shows ``merged`` is true. With ``delete_branch``, the head
    ref is then deleted via REST, only for a same-repo head; a failed deletion
    is a warning appended to the detail and never un-merges the result.
    """
    if not sha:
        return ArmResult(
            False, verdict, "PR was already clean but the verified head SHA is unknown"
        )
    proc = run(
        [
            "gh",
            "api",
            "-X",
            "PUT",
            f"repos/{repo}/pulls/{pr}/merge",
            "-f",
            f"merge_method={strategy}",
            "-f",
            f"sha={sha}",
        ]
    )
    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip()
        logger.warning("Direct merge of clean %s#%s refused: %s", repo, pr, err)
        return ArmResult(
            False, verdict, f"PR was already clean but direct merge refused: {err}"
        )
    check = run(["gh", "api", f"repos/{repo}/pulls/{pr}", "--jq", ".merged"])
    if check.returncode != 0 or check.stdout.strip().lower() != "true":
        return ArmResult(
            False,
            verdict,
            "PR was already clean; merge call succeeded but PR is not merged "
            "(could not verify the merged flag)",
        )
    logger.info("Merged clean %s#%s directly (%s).", repo, pr, strategy)
    detail = "merged (PR was already clean)"
    if delete_branch:
        detail += _delete_head_branch(repo, verdict, run)
    return ArmResult(False, verdict, detail, merged=True)


def _delete_head_branch(repo: str, verdict: HoldVerdict, run: CommandRunner) -> str:
    """Delete the merged PR's head ref; return a detail suffix ("" on success)."""
    if not (verdict.head_ref and verdict.head_in_base_repo):
        return "; branch not deleted (head is not a branch of this repo)"
    # Percent-encode the ref (keeping "/"): `gh api` reads a raw "#" as a URL
    # fragment, so `feat#one` would otherwise delete an unrelated `feat`.
    ref = quote(verdict.head_ref, safe="/")
    proc = run(["gh", "api", "-X", "DELETE", f"repos/{repo}/git/refs/heads/{ref}"])
    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip()
        logger.warning(
            "Merged %s but could not delete %s: %s", repo, verdict.head_ref, err
        )
        return f"; branch not deleted: {err}"
    return ""


def _withheld_detail(verdict: HoldVerdict) -> str:
    """``held`` for a reviewer hold; the missing evidence for an admission miss.

    Kept apart because "someone said no" and "nobody has reviewed this head"
    need different follow-ups (#6370).
    """
    if verdict.reasons:
        return "held"
    return f"not admitted: {'; '.join(verdict.admission)}"


def arm_auto_merge(
    repo: str,
    pr: int,
    *,
    strategy: str = "squash",
    delete_branch: bool = False,
    runner: CommandRunner | None = None,
    require_agent_review: bool = True,
) -> ArmResult:
    """Arm auto-merge on ``repo#pr`` unless a reviewer has held it back.

    This is the ONLY sanctioned way for fleet automation to arm auto-merge.
    Calling ``gh pr merge --auto`` directly bypasses the reviewer's decision and
    is what this module exists to stop.

    Preconditions: ``repo`` is ``owner/name``; ``strategy`` is squash, merge or
    rebase. Postcondition: no arm call of any kind (GraphQL or REST) is made
    unless :func:`evaluate_hold` returned not-held. If the GraphQL arm fails
    with the Claude Code cloud "GraphQL is not available" 403 (and only that),
    exactly one fallback ``PUT repos/{repo}/pulls/{pr}/ccr/auto_merge`` is made,
    and it is reported as armed only if the merge method GitHub stored equals
    ``strategy``; otherwise the arm is revoked with a ``DELETE`` on the same
    route, and a failed revoke is reported in the detail. If that PUT is refused
    with the "clean status" 422 (PR already mergeable), one direct
    ``PUT .../merge`` pinned to the verified head SHA is made instead (#1968),
    unless the base branch has a merge queue (or that cannot be determined), in
    which case one GraphQL ``enqueuePullRequest`` is attempted and never a
    direct merge.

    ``require_agent_review`` (#6370, default ``True``) demands an authenticated
    independent agent approval on the exact head with green CI before any of the
    writes above is attempted; all of them read one verdict, so that gate covers
    the arm, the fallback merge and the enqueue together.
    """
    run = runner or _default_runner
    verdict = evaluate_hold(
        repo, pr, runner=run, require_agent_review=require_agent_review
    )
    if verdict.held:
        logger.warning(
            "Refusing to arm auto-merge on %s#%s: %s", repo, pr, verdict.describe()
        )
        return ArmResult(False, verdict, _withheld_detail(verdict))

    cmd = ["gh", "pr", "merge", str(pr), "--repo", repo, f"--{strategy}", "--auto"]
    if delete_branch:
        cmd.append("--delete-branch")
    proc = run(cmd)
    if proc.returncode != 0 and GRAPHQL_BLOCKED_MARKER in (proc.stderr + proc.stdout):
        logger.info("GraphQL blocked; arming %s#%s via the REST route.", repo, pr)
        proc = run(
            [
                "gh",
                "api",
                "-X",
                "PUT",
                f"repos/{repo}/pulls/{pr}/ccr/auto_merge",
                "-f",
                f"merge_method={strategy}",
            ]
        )
        if proc.returncode == 0:
            reported = _put_body_merge_method(proc.stdout)
            stored = (
                reported
                if reported is not None
                else _stored_merge_method(repo, pr, run)
            )
            if stored != strategy:
                detail = (
                    f"REST route stored merge method {stored or 'none'!r}, "
                    f"not the requested {strategy!r}"
                )
                logger.warning("Not armed as requested on %s#%s: %s", repo, pr, detail)
                revoked, may_be_on = _revoke_rest_arm(repo, pr, run)
                full = f"{detail}; {revoked}"
                if may_be_on:
                    logger.error("DANGER %s#%s: %s", repo, pr, full)
                return ArmResult(False, verdict, full, auto_merge_may_be_on=may_be_on)
        elif CLEAN_STATUS_MARKER in (proc.stderr + proc.stdout).lower():
            if _base_has_merge_queue(repo, verdict.base_ref, run):
                return _enqueue_clean_pr(repo, pr, strategy, verdict, run)
            return _merge_clean_pr(
                repo, pr, strategy, verdict.head_sha, verdict, run, delete_branch
            )
    if proc.returncode != 0:
        detail = proc.stderr.strip() or proc.stdout.strip()
        logger.warning("Could not arm auto-merge on %s#%s: %s", repo, pr, detail)
        return ArmResult(False, verdict, detail)

    logger.info("Auto-merge armed on %s#%s (%s).", repo, pr, strategy)
    return ArmResult(True, verdict, "armed")


def enqueue_stalled_pr(
    repo: str,
    pr: int,
    *,
    strategy: str = "squash",
    runner: CommandRunner | None = None,
    require_agent_review: bool = True,
) -> ArmResult:
    """Enqueue a green, already-armed PR that the merge queue never picked up.

    GitHub sometimes leaves a PR armed while its checks run, then never adds it
    to the merge queue once they pass (#2018). Re-arming is what unsticks it;
    this does the same thing directly with one ``enqueuePullRequest`` pinned to
    the verified head SHA.

    Preconditions: the caller has seen auto-merge armed and the PR clean.
    Postconditions: nothing is enqueued unless :func:`evaluate_hold` returned
    not-held AND the base branch has a merge queue; a base without a queue is
    left alone (never merged directly); at most one GraphQL call is made.
    ``require_agent_review`` (#6370) applies here too — an existing arm is not
    evidence of a review, and re-enqueueing is a write of its own.
    """
    run = runner or _default_runner
    verdict = evaluate_hold(
        repo, pr, runner=run, require_agent_review=require_agent_review
    )
    if verdict.held:
        logger.warning("Refusing to enqueue %s#%s: %s", repo, pr, verdict.describe())
        return ArmResult(False, verdict, _withheld_detail(verdict))
    if not _base_has_merge_queue(repo, verdict.base_ref, run):
        return ArmResult(False, verdict, "base has no merge queue; left as is")
    return _enqueue_clean_pr(repo, pr, strategy, verdict, run)


def _emit(message: str) -> None:
    """Write one CLI result line to stdout (the interface callers read)."""
    sys.stdout.write(f"{message}\n")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI: ``automerge_guard.py <owner/repo> <pr> [--arm] [--strategy squash]``.

    Without ``--arm`` this only reports. Exit code 0 means "safe to arm", 1
    means held or not admitted (with ``--arm``, that arming did not happen), 2
    means ``--require-app-token`` refused a non-App token (GOV-1, #1917), 3 means
    an unverified REST arm could not be revoked (auto-merge may still be ON).
    """
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("repo", help="owner/name")
    parser.add_argument("pr", type=int)
    parser.add_argument("--arm", action="store_true", help="arm auto-merge if not held")
    parser.add_argument(
        "--strategy", default="squash", choices=["squash", "merge", "rebase"]
    )
    parser.add_argument("--delete-branch", action="store_true")
    parser.add_argument(
        "--require-app-token",
        action="store_true",
        help="exit 2 unless the active token is a GitHub App installation token",
    )
    parser.add_argument(
        "--allow-unreviewed",
        action="store_true",
        help="waive the independent exact-head agent review requirement (#6370) "
        "for generated automation PRs; reviewer holds still apply",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if not check_token_identity(require_app_token=args.require_app_token):
        return EXIT_IDENTITY_REFUSED

    require_agent_review = not args.allow_unreviewed
    if not require_agent_review:
        logger.warning(
            "WARNING: --allow-unreviewed waives the exact-head agent review "
            "requirement on %s#%s (#6370).",
            args.repo,
            args.pr,
        )

    if args.arm:
        result = arm_auto_merge(
            args.repo,
            args.pr,
            strategy=args.strategy,
            delete_branch=args.delete_branch,
            require_agent_review=require_agent_review,
        )
        if result.armed:
            _emit(f"armed {args.repo}#{args.pr}")
            return 0
        if result.merged:
            _emit(
                f"merged {args.repo}#{args.pr} ({args.strategy}; PR was already clean)"
            )
            return 0
        if result.auto_merge_may_be_on:
            _emit(f"DANGER NOT armed {args.repo}#{args.pr}: {result.reason()}")
            return EXIT_ARM_MAY_BE_ON
        _emit(f"NOT armed {args.repo}#{args.pr}: {result.reason()}")
        return 1

    verdict = evaluate_hold(
        args.repo, args.pr, require_agent_review=require_agent_review
    )
    _emit(f"{args.repo}#{args.pr}: {verdict.describe()}")
    return 1 if verdict.held else 0


if __name__ == "__main__":
    raise SystemExit(main())
