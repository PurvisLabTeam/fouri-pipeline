"""The `fouri-update` command: the newest release checked out and the environment synced.

`main` starts the update in a separate process, or with `--run` runs the update. `run_update`
checks out the newest release tag in a clone and runs `uv sync --locked`. `start_update` starts
`run_update` in a separate process, from a copy of `fouri/update.py`. `newest_release` returns the
newest release tag at the clone's `origin` remote. `installed_release` returns the release tag
checked out in a clone. `changed_files` returns the tracked files with uncommitted changes.
`release_version` returns the version numbers of a release tag. The module imports only the
Python standard library.

Notes
-----
A release tag has the form `vMAJOR.MINOR.PATCH` (`RELEASE_TAG`, e.g., `v1.1.0`). A tag of another
form (e.g., `v1.1.0-rc1`) is not a release tag. A clone is current when the release tag checked
out is the newest release tag at `origin` or a newer one.

    fouri-update
    fouri-update --run --clone fouri-pipeline --wait-for 4242 --report update.json --reopen

The exit code of `--run` is 0 when updated or current, 1 when failed, and 2 when refused.

Given `--report`, `run_update` writes the outcome file as a JSON object with keys:

- `outcome`: `updated`, `current`, `refused`, or `failed`.
- `from`: the release tag checked out before the update. The commit's short hash when the clone
  was not on a release tag.
- `to`: the newest release tag, to be checked out. For `current`, equal to `from`. Empty when the
  update ended before the newest release tag was found.
- `error`: the refusal or failure message. Empty for `updated` and `current`.

    {"outcome": "failed", "from": "v1.0.0", "to": "v1.1.0",
     "error": "uv sync failed: uv sync --locked exited with code 1. Back on v1.0.0."}
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

RELEASE_TAG: re.Pattern[str] = re.compile(r"v([0-9]+)\.([0-9]+)\.([0-9]+)")
REPOSITORY: str = "https://github.com/PurvisLabTeam/fouri-pipeline"
GIT_TIMEOUT: int = 30


def release_version(tag: str) -> tuple[int, int, int] | None:
    """Return the version numbers of `tag`, or None when `tag` is not a release tag."""
    match = RELEASE_TAG.fullmatch(tag)
    if match is None:
        return None
    return int(match[1]), int(match[2]), int(match[3])


def _no_window() -> int:
    if sys.platform == "win32":
        return subprocess.CREATE_NO_WINDOW
    return 0


def _git(clone: Path, *args: str, timeout: float | None = None) -> str:
    result = subprocess.run(
        ["git", *args],
        cwd=clone,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
        timeout=timeout,
        check=True,
        creationflags=_no_window(),
    )
    return result.stdout


def newest_release(clone: Path) -> str | None:
    """Return the newest release tag at the clone's `origin` remote, or None when there is none.

    Runs `git ls-remote --tags origin` in `clone`, with a timeout of `GIT_TIMEOUT` seconds. Peeled
    tag lines (ending in `^{}`) and tags that are not release tags are excluded. A failure of git
    raises `subprocess.CalledProcessError`, `subprocess.TimeoutExpired`, or `OSError`.

    Parameters
    ----------
    clone : Path
        The clone's directory.

    Returns
    -------
    str | None
        The release tag with the highest version (e.g., `v1.10.0` over `v1.9.0`). None when
        `origin` does not have any release tag.
    """
    releases: list[tuple[tuple[int, int, int], str]] = []
    for line in _git(clone, "ls-remote", "--tags", "origin", timeout=GIT_TIMEOUT).splitlines():
        ref = line.partition("\t")[2]
        if ref.endswith("^{}"):
            continue
        tag = ref.removeprefix("refs/tags/")
        version = release_version(tag)
        if version is not None:
            releases.append((version, tag))
    return max(releases)[1] if releases else None


def installed_release(clone: Path) -> str | None:
    """Return the release tag checked out in `clone`, or None when there is none or git fails."""
    try:
        tag = _git(clone, "describe", "--tags", "--exact-match", "HEAD", timeout=GIT_TIMEOUT).strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return tag if RELEASE_TAG.fullmatch(tag) else None


def changed_files(clone: Path) -> list[str]:
    """Return the tracked files with uncommitted changes in a clone.

    Runs `git status --porcelain --untracked-files=no` in `clone`. A failure of git raises
    `subprocess.CalledProcessError` or `OSError`.

    Parameters
    ----------
    clone : Path
        The clone's directory.

    Returns
    -------
    list[str]
        The paths relative to `clone` (e.g., `src/fouri/run.py`). Empty when no tracked file has
        changes.
    """
    output = _git(clone, "status", "--porcelain", "--untracked-files=no")
    return [line[3:] for line in output.splitlines() if line]


def run_update(clone: Path, *, wait_for: int | None = None, report: Path | None = None, reopen: bool = False) -> int:
    """Check out the newest release tag in a clone, sync the environment, and return the exit code.

    Waits for the process `wait_for` to end, when given. Refuses a clone with uncommitted changes to
    tracked files (`changed_files`), changing nothing. Finds `uv` on `PATH`, else in `~/.local/bin`.
    Finds the newest release tag (`newest_release`) and ends when `clone` is at the tag already.
    Otherwise runs `git fetch --tags origin`, `git checkout` of the tag, and `uv sync --locked`.
    When one of these fails, checks out the commit that `clone` was on before and runs `uv sync
    --locked` again. Prints each step.

    Parameters
    ----------
    clone : Path
        The clone's directory.
    wait_for : int | None, default=None
        The process ID of the app. None skips the wait.
    report : Path | None, default=None
        The path to the outcome file, in the layout given in the module's `Notes`. None writes no
        outcome file.
    reopen : bool, default=False
        Whether to start the clone's `fouri-pipeline` launcher at the end, whatever the outcome.

    Returns
    -------
    int
        0 when updated or already at the newest release, 1 when failed, and 2 when refused.
    """
    try:
        code, outcome = _update(clone, wait_for)
        if report is not None:
            report.write_text(json.dumps(outcome), encoding="utf-8")
        return code
    finally:
        if reopen:
            _reopen(clone)


def start_update(
    clone: Path, *, wait_for: int | None = None, report: Path | None = None, reopen: bool = False
) -> None:
    """Start `run_update` in a separate process, from a copy of `fouri/update.py`.

    Copies `fouri/update.py` to a new temporary directory, left in place. Runs the copy with the
    base Python interpreter (`sys._base_executable`) in isolated mode (`-I`), passing `--run`,
    `clone`, and the arguments given. On Windows, the interpreter is the `python.exe` beside the
    base interpreter. The process outlives the caller. Without `report`, the process writes to the
    caller's console. With `report`, the process opens a console window of its own on Windows. On
    Linux and macOS, the process writes its output to `update.log` beside `report`, replacing an
    existing file. A failure to copy the file or to start the process raises `OSError`.

    Parameters
    ----------
    clone : Path
        The clone's directory.
    wait_for : int | None, default=None
        The process ID passed to `run_update`. None skips the wait.
    report : Path | None, default=None
        The path to the outcome file passed to `run_update`. None writes no outcome file.
    reopen : bool, default=False
        Whether `run_update` starts the clone's `fouri-pipeline` launcher at the end.
    """
    copy = Path(tempfile.mkdtemp(prefix="fouri-update-")) / "update.py"
    shutil.copy2(Path(__file__), copy)
    command = [_python(), "-I", str(copy), "--run", "--clone", str(clone)]
    if wait_for is not None:
        command += ["--wait-for", str(wait_for)]
    if report is not None:
        command += ["--report", str(report)]
    if reopen:
        command.append("--reopen")
    if report is None:
        subprocess.Popen(command)
        return
    if sys.platform == "win32":
        subprocess.Popen(command, creationflags=subprocess.CREATE_NEW_CONSOLE)
        return
    with open(report.parent / "update.log", "wb") as log:
        subprocess.Popen(
            command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )


def _python() -> str:
    base = Path(getattr(sys, "_base_executable", sys.executable))
    if sys.platform == "win32":
        return str(base.with_name("python.exe"))
    return str(base)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the `fouri-update` command and return the exit code.

    Without `--run`, starts the update in a separate process (`start_update`) on the clone that
    holds `fouri/update.py`. With `--run`, runs `run_update` on `--clone` with `--wait-for`,
    `--report`, and `--reopen`.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        The command-line arguments. None reads `sys.argv`.

    Returns
    -------
    int
        Without `--run`, 0 when the process starts and 1 when the process does not start. With
        `--run`, the exit code of `run_update`.
    """
    parser = argparse.ArgumentParser(prog="fouri-update", description="Update the 4i pipeline to the newest release.")
    parser.add_argument("--run", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--clone", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--wait-for", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--report", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--reopen", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.run:
        if args.clone is None:
            parser.error("--clone is required with --run")
        return run_update(args.clone, wait_for=args.wait_for, report=args.report, reopen=args.reopen)
    _say("The update runs in a separate process; its progress follows.")
    try:
        start_update(Path(__file__).resolve().parents[2])
    except OSError as error:
        _say(f"Update not started: {_reason(error)}.")
        return 1
    return 0


def _update(clone: Path, wait_for: int | None) -> tuple[int, dict[str, str]]:
    if wait_for is not None:
        _say("Waiting for the app to close.")
        _wait_for_exit(wait_for)
    installed = installed_release(clone)
    try:
        commit = _git(clone, "rev-parse", "HEAD").strip()
        source = installed or _git(clone, "rev-parse", "--short", "HEAD").strip()
    except (OSError, subprocess.SubprocessError) as error:
        return _not_started(f"git rev-parse failed: {_reason(error)}", installed or "")
    try:
        changed = changed_files(clone)
    except (OSError, subprocess.SubprocessError) as error:
        return _not_started(f"git status failed: {_reason(error)}", source)
    if changed:
        files = ", ".join(changed)
        _say(
            f"Not updated: these tracked files have changes: {files}. "
            "Commit or discard the changes, then run fouri-update again."
        )
        return 2, _outcome("refused", source, error=f"These tracked files have changes: {files}.")
    uv = _find_uv()
    if uv is None:
        return _not_started("uv was not found on PATH or in ~/.local/bin", source)
    try:
        newest = newest_release(clone)
    except (OSError, subprocess.SubprocessError) as error:
        return _not_started(f"git ls-remote failed: {_reason(error)}", source)
    if newest is None:
        _say("No release found at origin.")
        return 1, _outcome("failed", source, error="No release found at origin.")
    if installed is not None and _at_or_above(installed, newest):
        _say(f"Already at {installed}, the newest release.")
        return 0, _outcome("current", source, installed)
    failure = _install(clone, uv, newest)
    if failure is None:
        _say(f"Updated from {source} to {newest}.")
        return 0, _outcome("updated", source, newest)
    step, reason = failure
    failed = f"{step} failed: {reason}."
    _say(f"Returning to {source}.")
    returning = _return_to(clone, uv, commit)
    if returning is None:
        _say(f"Update to {newest} failed at {step}: {reason}. Back on {source}.")
        return 1, _outcome("failed", source, newest, f"{failed} Back on {source}.")
    by_hand = (
        f"Returning to {source} failed as well: {returning}. In {clone}, run git checkout {source}, then uv sync."
    )
    _say(f"Update to {newest} failed at {step}: {reason}.")
    _say(by_hand)
    return 1, _outcome("failed", source, newest, f"{failed} {by_hand}")


def _at_or_above(installed: str, newest: str) -> bool:
    current = release_version(installed)
    target = release_version(newest)
    return current is not None and target is not None and current >= target


def _install(clone: Path, uv: str, tag: str) -> tuple[str, str] | None:
    _say("Fetching the release tags.")
    try:
        _git(clone, "fetch", "--tags", "origin")
    except (OSError, subprocess.SubprocessError) as error:
        return "git fetch", _reason(error)
    _say(f"Checking out {tag}.")
    try:
        _git(clone, "checkout", "--quiet", tag)
    except (OSError, subprocess.SubprocessError) as error:
        return "git checkout", _reason(error)
    reason = _sync(clone, uv)
    return None if reason is None else ("uv sync", reason)


def _return_to(clone: Path, uv: str, commit: str) -> str | None:
    try:
        _git(clone, "checkout", "--quiet", commit)
    except (OSError, subprocess.SubprocessError) as error:
        return _reason(error)
    return _sync(clone, uv)


def _sync(clone: Path, uv: str) -> str | None:
    _say("Running uv sync --locked.")
    try:
        code = subprocess.run([uv, "sync", "--locked"], cwd=clone, stdin=subprocess.DEVNULL, check=False).returncode
    except OSError as error:
        return _reason(error)
    return None if code == 0 else f"uv sync --locked exited with code {code}"


def _find_uv() -> str | None:
    found = shutil.which("uv")
    if found:
        return found
    fallback = Path.home() / ".local" / "bin" / ("uv.exe" if sys.platform == "win32" else "uv")
    return str(fallback) if fallback.is_file() else None


def _wait_for_exit(pid: int) -> None:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        synchronize = 0x00100000
        infinite = 0xFFFFFFFF
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        handle = kernel32.OpenProcess(synchronize, False, pid)
        if handle:
            kernel32.WaitForSingleObject(handle, infinite)
            kernel32.CloseHandle(handle)
        return
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        except PermissionError:
            pass
        time.sleep(0.5)


def _launcher(clone: Path) -> Path:
    if sys.platform == "win32":
        return clone / ".venv" / "Scripts" / "fouri-pipeline.exe"
    return clone / ".venv" / "bin" / "fouri-pipeline"


def _detached() -> int:
    if sys.platform == "win32":
        return subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    return 0


def _reopen(clone: Path) -> None:
    try:
        subprocess.Popen(
            [str(_launcher(clone))],
            cwd=clone,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
            creationflags=_detached(),
        )
    except OSError as error:
        _say(f"The app was not reopened: {_reason(error)}. Start it from its shortcut.")


def _not_started(reason: str, source: str) -> tuple[int, dict[str, str]]:
    text = f"Update not started: {reason}."
    _say(text)
    return 1, _outcome("failed", source, error=text)


def _outcome(outcome: str, source: str, target: str = "", error: str = "") -> dict[str, str]:
    return {"outcome": outcome, "from": source, "to": target, "error": error}


def _reason(error: BaseException) -> str:
    text = str(error)
    if isinstance(error, subprocess.CalledProcessError) and isinstance(error.stderr, str):
        lines = error.stderr.splitlines()
        marked = [index for index, line in enumerate(lines) if line.startswith(("fatal:", "error:"))]
        if marked:
            text = lines[marked[0]].split(":", 1)[1].strip()
            listed = [
                line.strip()
                for line in itertools.takewhile(lambda line: line.startswith("\t"), lines[marked[0] + 1 :])
            ]
            if listed:
                text = f"{text} {', '.join(listed)}"
        elif any(line.strip() for line in lines):
            text = [line.strip() for line in lines if line.strip()][-1]
    elif isinstance(error, OSError) and error.strerror and error.filename:
        text = f"{error.strerror}: {error.filename}"
    return text.rstrip(".:")


def _say(text: str) -> None:
    print(text, flush=True)


if __name__ == "__main__":
    sys.exit(main())
