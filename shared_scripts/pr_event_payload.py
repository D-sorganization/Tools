"""Event-payload reading and validation for ``shared_scripts.pr_closing_ref``.

Every failure is an ``EventError`` carrying a fixed reason code; contributor
text is never placed in an error message.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

MAX_ISSUE_NUMBER = 2_147_483_647  # GitHub issue/PR numbers fit signed int32.


class ErrorReason(StrEnum):
    """Fixed reasons carried by an ERROR status line."""

    EVENT_MISSING = "event_missing"
    EVENT_UNREADABLE = "event_unreadable"
    EVENT_ENCODING = "event_encoding"
    EVENT_INVALID = "event_invalid"
    METADATA_INVALID = "metadata_invalid"


class EventError(ValueError):
    """Event payload or metadata problem carrying a fixed reason code."""

    def __init__(self, code: ErrorReason, message: str) -> None:
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class PullRequest:
    """The event-payload fields the lint needs, validated once."""

    repository: str
    number: int
    title: str
    body: str
    labels: tuple[str, ...]
    author: str


def read_event_payload(path: str | None) -> dict[str, Any]:
    """Read the GitHub event JSON file; raise ``EventError`` with a fixed code."""
    if not path:
        raise EventError(ErrorReason.EVENT_MISSING, "GITHUB_EVENT_PATH is not set")
    try:
        raw = Path(path).read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise EventError(
            ErrorReason.EVENT_ENCODING, "event file is not valid UTF-8"
        ) from exc
    except OSError as exc:
        detail = exc.strerror or exc.__class__.__name__
        raise EventError(
            ErrorReason.EVENT_UNREADABLE, f"cannot read the event file: {detail}"
        ) from exc
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise EventError(
            ErrorReason.EVENT_INVALID, "event file is not valid JSON"
        ) from exc
    if not isinstance(payload, dict):
        raise EventError(
            ErrorReason.EVENT_INVALID, "event payload must be a JSON object"
        )
    return payload


def _required_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EventError(
            ErrorReason.METADATA_INVALID,
            f"pull_request.{field} must be a non-blank string",
        )
    return value


def _optional_text(value: object, field: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise EventError(
            ErrorReason.METADATA_INVALID,
            f"pull_request.{field} must be a string or null",
        )
    return value


def _labels(value: object) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise EventError(
            ErrorReason.METADATA_INVALID, "pull_request.labels must be a list"
        )
    names: list[str] = []
    for item in value:
        name = item.get("name") if isinstance(item, dict) else None
        if not isinstance(name, str):
            raise EventError(
                ErrorReason.METADATA_INVALID,
                "pull_request.labels entries must be objects with a string name",
            )
        names.append(name)
    return tuple(names)


def _author(value: object) -> str:
    login = value.get("login") if isinstance(value, dict) else None
    if not isinstance(login, str) or not login:
        raise EventError(
            ErrorReason.METADATA_INVALID, "pull_request.user.login must be a string"
        )
    return login


def pull_request_from_event(payload: Mapping[str, Any]) -> PullRequest:
    """Extract and validate the pull-request metadata from the payload."""
    pull = payload.get("pull_request")
    repository = payload.get("repository")
    if not isinstance(pull, dict) or not isinstance(repository, dict):
        raise EventError(
            ErrorReason.METADATA_INVALID,
            "event payload has no pull_request or repository object",
        )
    repo_name = repository.get("full_name")
    if not isinstance(repo_name, str) or "/" not in repo_name:
        raise EventError(
            ErrorReason.METADATA_INVALID, "repository.full_name must be owner/name"
        )
    number = pull.get("number")
    if (
        isinstance(number, bool)
        or not isinstance(number, int)
        or not 1 <= number <= MAX_ISSUE_NUMBER
    ):
        raise EventError(
            ErrorReason.METADATA_INVALID,
            "pull_request.number must be a positive integer",
        )
    return PullRequest(
        repository=repo_name,
        number=number,
        title=_required_text(pull.get("title"), "title"),
        body=_optional_text(pull.get("body"), "body"),
        labels=_labels(pull.get("labels")),
        author=_author(pull.get("user")),
    )
