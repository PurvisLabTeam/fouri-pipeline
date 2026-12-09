"""The app's check for a newer release and the outcome of the last update.

`find_offer` checks a clone for a release newer than the release checked out. `read_outcome` reads
and deletes the outcome file written by `fouri-update` (`fouri.update`).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
from dataclasses import dataclass
from pathlib import Path

from fouri.update import GIT_TIMEOUT, installed_release, newest_release, release_version

OUTCOME_NAME = "update.json"
OUTCOME_KEYS = ("outcome", "from", "to", "error")


@dataclass(frozen=True)
class Offer:
    """A newer release found at `origin`, paired with the installed release tag."""

    installed: str
    newest: str


async def find_offer(clone: Path) -> Offer | None:
    """Return an `Offer` for a newer release, or None when none exists or the check fails."""
    try:
        return await asyncio.wait_for(asyncio.to_thread(_offer, clone), GIT_TIMEOUT)
    except Exception:
        return None


def _offer(clone: Path) -> Offer | None:
    installed = installed_release(clone)
    if installed is None:
        return None
    newest = newest_release(clone)
    if newest is None:
        return None
    installed_version = release_version(installed)
    newest_version = release_version(newest)
    if installed_version is None or newest_version is None or newest_version <= installed_version:
        return None
    return Offer(installed, newest)


def read_outcome(path: Path) -> dict[str, str] | None:
    """Read and delete the outcome file at `path`, or return None when absent or not readable."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError:
        text = ""
    with contextlib.suppress(OSError):
        path.unlink()
    try:
        value = json.loads(text)
    except ValueError:
        return None
    if not isinstance(value, dict) or set(value) != set(OUTCOME_KEYS):
        return None
    outcome = {key: value[key] for key in OUTCOME_KEYS}
    if not all(isinstance(item, str) for item in outcome.values()):
        return None
    return {key: str(item) for key, item in outcome.items()}
