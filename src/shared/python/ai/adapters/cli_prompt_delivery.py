"""Prompt delivery preparation for subscription CLI adapters (Tools #5727 wave 1.2)."""

from __future__ import annotations

import os
import tempfile
from collections.abc import Sequence
from pathlib import Path

from shared.python.compatibility import StrEnum

_WINDOWS_ARGV_PROMPT_LIMIT = 30_000
_WIN_CMD_UNSAFE_CHARS = ("\r", "\n", '"', "%", "^", "&", "<", ">", "|")


class PromptDelivery(StrEnum):
    """How a prompt is delivered to the CLI child process."""

    STDIN = "stdin"
    ARGV = "argv"
    TEMP_FILE = "temp_file"
    AUTO = "auto"


def prepare_argv_and_prompt(
    argv: list[str],
    *,
    prompt: str | None,
    prompt_delivery: PromptDelivery,
) -> tuple[list[str], str | None, bytes | None]:
    """Return launch argv plus the stdin payload or temp-file prompt path."""
    if prompt is None or prompt == "":
        return argv, None, None
    delivery = _resolve_prompt_delivery(argv, prompt, prompt_delivery)
    if delivery is PromptDelivery.STDIN:
        return _argv_without_prompt_placeholders(argv), None, prompt.encode("utf-8")
    if delivery is PromptDelivery.ARGV:
        argv_copy = list(argv)
        if "-p" in argv_copy:
            index = argv_copy.index("-p")
            if index + 1 < len(argv_copy):
                argv_copy[index + 1] = prompt
                return argv_copy, None, None
        return [*argv_copy, prompt], None, None
    prompt_path = _write_temp_prompt(prompt)
    return _argv_without_prompt_placeholders(argv), prompt_path, None


def _resolve_prompt_delivery(
    argv: Sequence[str], prompt: str, delivery: PromptDelivery
) -> PromptDelivery:
    if delivery is not PromptDelivery.AUTO:
        return delivery
    if len(prompt) > _WINDOWS_ARGV_PROMPT_LIMIT:
        return PromptDelivery.STDIN
    if (
        os.name == "nt"
        and argv
        and argv[0].lower().endswith((".cmd", ".bat"))
        and any(ch in prompt for ch in _WIN_CMD_UNSAFE_CHARS)
    ):
        return PromptDelivery.STDIN
    argv_style = "-p" in argv or "exec" in argv
    return PromptDelivery.ARGV if argv_style else PromptDelivery.STDIN


def _argv_without_prompt_placeholders(argv: Sequence[str]) -> list[str]:
    if "-p" not in argv:
        return list(argv)
    cleaned: list[str] = []
    skip_next = False
    for arg in argv:
        if skip_next:
            skip_next = False
            continue
        if arg == "-p":
            skip_next = True
            continue
        cleaned.append(arg)
    return cleaned


def _write_temp_prompt(prompt: str) -> str:
    handle, path = tempfile.mkstemp(prefix="sidekick-cli-prompt-", suffix=".txt")
    os.close(handle)
    Path(path).write_text(prompt, encoding="utf-8")
    return path
