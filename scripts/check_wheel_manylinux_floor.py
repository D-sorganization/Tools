"""Refuse a Linux ai_backend wheel whose manylinux floor exceeds the fleet ceiling.

The ``linux-wheel-qualify`` job installs a wheel built by a *different* runner,
so the wheel's ``manylinux`` tag decides whether any runner can install it. The
tag used to follow whichever glibc the build host had: the bundled SQLite C
source is compiled against that host's headers, and on glibc 2.38+ hosts glibc
redirects ``strtol``/``sscanf`` to ``__isoc23_strtol``/``__isoc23_sscanf``, both
versioned ``GLIBC_2.38``. The artifact therefore came out
``manylinux_2_38_x86_64`` and pip refused it on the glibc 2.35/2.36 fleet hosts
with "is not a supported wheel on this platform".

The build job now pins the floor with ``maturin --zig --compatibility
manylinux_2_28``. This oracle reads the produced artifact and refuses any floor
above the pinned ceiling, so the job fails at build time on the runner that
caused it instead of on whichever host later draws the qualify job.

Exit codes: ``0`` admissible, ``1`` floor above the ceiling (or no well-formed
manylinux tag), ``2`` usage error.
"""

from __future__ import annotations

import argparse
import logging
import re
from typing import Any

from qualify_ai_backend_wheel import wheel_platform_tags

LOGGER = logging.getLogger("check_wheel_manylinux_floor")

GlbcVersion = tuple[int, int]

# PEP 600 versioned tags carry their own glibc floor. The three pre-PEP 600
# aliases still appear on older wheels. Both forms match as a whole tag: a host
# reports the architecture too, so a tag without a known one installs nowhere.
MANYLINUX_TAG_RE = re.compile(
    r"manylinux_(0|[1-9][0-9]*)_(0|[1-9][0-9]*)_(?:x86_64|aarch64)"
)
LEGACY_MANYLINUX_FLOORS: dict[str, GlbcVersion] = {
    "manylinux1_x86_64": (2, 5),
    "manylinux2010_x86_64": (2, 12),
    "manylinux2014_x86_64": (2, 17),
    "manylinux2014_aarch64": (2, 17),
}
GLIBC_ARG_RE = re.compile(r"^(\d+)\.(\d+)$")


class WheelFloorError(ValueError):
    """A wheel whose glibc floor cannot be read or exceeds the ceiling."""


def _manylinux_floor(tag: str) -> GlbcVersion | None:
    """The glibc floor a well-formed ``manylinux`` tag states, else ``None``."""
    legacy = LEGACY_MANYLINUX_FLOORS.get(tag)
    if legacy is not None:
        return legacy
    match = MANYLINUX_TAG_RE.fullmatch(tag)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(2))


def _require_basename(wheel_file: Any) -> str:
    if not isinstance(wheel_file, str) or not wheel_file.strip():
        raise WheelFloorError(f"not a wheel basename: {wheel_file!r}")
    return wheel_file.strip()


def wheel_glibc_floor(wheel_file: Any) -> GlbcVersion:
    """Lowest glibc floor the wheel's platform tags state.

    Postcondition: a wheel carrying several compatible tags reports the lowest
    of them, because pip installs on the highest tag the host satisfies, so one
    admissible tag is enough. A ``linux_x86_64`` or ``musllinux`` wheel states
    no glibc floor and is refused rather than guessed.
    """
    basename = _require_basename(wheel_file)
    try:
        tags = wheel_platform_tags(basename)
    except ValueError as exc:  # not a PEP 427 basename at all
        raise WheelFloorError(f"{basename}: {exc}") from exc
    floors = [floor for tag in tags if (floor := _manylinux_floor(tag)) is not None]
    if not floors:
        raise WheelFloorError(
            f"{basename}: platform tags {'.'.join(tags)} state no manylinux "
            "glibc floor, so no older glibc host can install it"
        )
    return min(floors)


def _spell(version: GlbcVersion) -> str:
    return f"{version[0]}.{version[1]}"


def _tag_spelling(version: GlbcVersion) -> str:
    return f"manylinux_{version[0]}_{version[1]}"


def assert_installs_on_glibc(wheel_file: Any, ceiling: GlbcVersion) -> GlbcVersion:
    """Raise unless the wheel's floor is at or below ``ceiling``.

    Returns the wheel's floor so the caller can report it. The ceiling is the
    oldest glibc any Linux fleet runner reports; exceeding it is the routing
    defect this module exists to catch, not a warning.
    """
    floor = wheel_glibc_floor(wheel_file)
    if floor > ceiling:
        raise WheelFloorError(
            f"{_require_basename(wheel_file)}: floor {_tag_spelling(floor)} "
            f"exceeds the pinned ceiling {_tag_spelling(ceiling)} "
            f"(glibc {_spell(ceiling)}); a runner below glibc {_spell(floor)} "
            "would refuse it as 'not a supported wheel on this platform'"
        )
    return floor


def _parse_glibc(text: str) -> GlbcVersion:
    match = GLIBC_ARG_RE.match(text.strip())
    if match is None:
        raise ValueError(f"max-glibc must look like 2.28, got {text!r}")
    return int(match.group(1)), int(match.group(2))


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--wheel", required=True, help="wheel basename to check")
    parser.add_argument(
        "--max-glibc",
        required=True,
        help="oldest glibc the artifact must install on, e.g. 2.28",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Check one wheel's manylinux floor against the pinned ceiling."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        ceiling = _parse_glibc(args.max_glibc)
    except ValueError as exc:
        LOGGER.error("%s", exc)
        return 2
    try:
        floor = assert_installs_on_glibc(args.wheel, ceiling)
    except WheelFloorError as exc:
        LOGGER.error("%s", exc)
        return 1
    LOGGER.info(
        "OK: %s carries %s, within the pinned ceiling %s",
        args.wheel,
        _tag_spelling(floor),
        _tag_spelling(ceiling),
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
