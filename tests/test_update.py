import asyncio
import json
import subprocess
from pathlib import Path

import pytest

from fouri import update
from fouri.app.updates import Offer, find_offer

TAGS = ["v1.2.0", "v1.9.0", "v1.10.0", "v2.0.0-rc1"]
FAILED_SYNC = "uv sync --locked exited with code 1"


def _git(folder: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=folder, capture_output=True, encoding="utf-8", check=True, stdin=subprocess.DEVNULL
    ).stdout.strip()


@pytest.fixture
def origin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    settings = tmp_path / "gitconfig"
    settings.write_text(
        "[user]\n\tname = Test\n\temail = test@example.com\n[init]\n\tdefaultBranch = main\n", encoding="utf-8"
    )
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(settings))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    folder = tmp_path / "origin"
    folder.mkdir()
    _git(folder, "init", "--quiet")
    for text in [*TAGS, "unreleased"]:
        (folder / "version.txt").write_text(text + "\n", encoding="utf-8")
        _git(folder, "add", "version.txt")
        _git(folder, "commit", "--quiet", "-m", text)
        if text in TAGS:
            _git(folder, "tag", "-a", text, "-m", text)
    return folder


def _clone(origin: Path, tag: str | None) -> Path:
    clone = origin.parent / "clone"
    _git(origin.parent, "clone", "--quiet", str(origin), str(clone))
    if tag is not None:
        _git(clone, "checkout", "--quiet", tag)
    return clone


class _Syncs:
    def __init__(self) -> None:
        self.commits: list[str] = []
        self.results: list[str | None] = []

    def __call__(self, clone: Path, uv: str) -> str | None:
        self.commits.append(_git(clone, "rev-parse", "HEAD"))
        return self.results.pop(0) if self.results else None


@pytest.fixture
def syncs(monkeypatch: pytest.MonkeyPatch) -> _Syncs:
    stand_in = _Syncs()
    monkeypatch.setattr(update, "_find_uv", lambda: "uv")
    monkeypatch.setattr(update, "_sync", stand_in)
    return stand_in


def _outcome(path: Path) -> dict[str, str]:
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_update_checks_out_the_newest_release_by_version_number(
    origin: Path, syncs: _Syncs, tmp_path: Path
) -> None:
    clone = _clone(origin, "v1.9.0")
    report = tmp_path / "update.json"

    exit_code = update.run_update(clone, report=report)

    assert exit_code == 0
    assert update.installed_release(clone) == "v1.10.0"
    assert syncs.commits == [_git(clone, "rev-parse", "v1.10.0^{commit}")]
    assert _outcome(report) == {"outcome": "updated", "from": "v1.9.0", "to": "v1.10.0", "error": ""}


def test_a_clone_with_a_changed_tracked_file_is_refused_and_left_as_it_was(
    origin: Path, syncs: _Syncs, tmp_path: Path
) -> None:
    clone = _clone(origin, "v1.9.0")
    before = _git(clone, "rev-parse", "HEAD")
    (clone / "version.txt").write_text("changed by hand\n", encoding="utf-8")
    report = tmp_path / "update.json"

    exit_code = update.run_update(clone, report=report)

    assert exit_code == 2
    assert _git(clone, "rev-parse", "HEAD") == before
    assert (clone / "version.txt").read_text(encoding="utf-8") == "changed by hand\n"
    assert syncs.commits == []
    assert _outcome(report)["outcome"] == "refused"


def test_a_failed_sync_returns_the_clone_to_the_commit_it_was_on(origin: Path, syncs: _Syncs, tmp_path: Path) -> None:
    clone = _clone(origin, "v1.9.0")
    before = _git(clone, "rev-parse", "HEAD")
    syncs.results = [FAILED_SYNC]
    report = tmp_path / "update.json"

    exit_code = update.run_update(clone, report=report)

    assert exit_code == 1
    assert _git(clone, "rev-parse", "HEAD") == before
    assert syncs.commits == [_git(clone, "rev-parse", "v1.10.0^{commit}"), before]
    outcome = _outcome(report)
    assert (outcome["outcome"], outcome["from"], outcome["to"]) == ("failed", "v1.9.0", "v1.10.0")


def test_a_clone_at_the_newest_release_is_left_as_it_is(origin: Path, syncs: _Syncs, tmp_path: Path) -> None:
    clone = _clone(origin, "v1.10.0")
    report = tmp_path / "update.json"

    exit_code = update.run_update(clone, report=report)

    assert exit_code == 0
    assert update.installed_release(clone) == "v1.10.0"
    assert syncs.commits == []
    assert _outcome(report)["outcome"] == "current"


@pytest.mark.parametrize(
    ("tag", "offer"),
    [("v1.9.0", Offer("v1.9.0", "v1.10.0")), ("v1.10.0", None), (None, None)],
    ids=["older-release", "newest-release", "branch"],
)
def test_the_app_offers_only_a_newer_release(origin: Path, tag: str | None, offer: Offer | None) -> None:
    clone = _clone(origin, tag)

    assert asyncio.run(find_offer(clone)) == offer
