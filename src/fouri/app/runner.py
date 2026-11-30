"""Runs of pipeline steps started from the app, each step in a subprocess.

`Run` starts the steps of a run in sequence, each through `python -m fouri.run`, and reads each
step's progress file (`fouri.report`). A run's files are in `fouri-app/<run id>/` under the system's
temporary directory. For each step, the directory holds the settings file `<step>.settings.json`,
the progress file `<step>.jsonl`, the stop file `<step>.jsonl.stop` after a stop, and the step's
standard output and standard error in `<step>.log`. The run id is the run's start time in ISO 8601
basic format (e.g., `20261109T173005`), with `-2`, `-3`, and so on appended when a directory of that
name exists. `read_progress` reads the new lines of a progress file. `time_left` estimates the time
left for a bar.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import signal
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, Literal, cast

from fouri import report
from fouri.run import STEP_NAMES
from fouri.run import command as step_command
from fouri.status import Step

Outcome = Literal["done", "failed", "stopped"]
OUTCOMES = ("done", "failed", "stopped")
RUNS_FOLDER = "fouri-app"
TRACEBACK = "Traceback (most recent call last):"
PRINTED_NOTHING = "No output on stdout or stderr."


@dataclass(frozen=True)
class StepRequest:
    """A step requested for a run, with the wells and settings passed to the step's subprocess."""

    step: Step
    wells: list[str] | None
    settings: dict[str, Any]
    images: int | None = None


@dataclass
class Bar:
    """A progress bar reported by a step, as of the bar's latest line in the progress file."""

    bar: int
    parent: int | None
    desc: str
    unit: str
    total: float | None
    done: float
    note: str
    closed: bool
    started: float | None  # the time on its open line, None when the line carries no time
    updated: float | None  # the time on its latest line


def time_left(bar: Bar, now: float) -> float | None:
    """Return a bar's seconds left, or None when the bar is closed or has no total or rate yet."""
    if bar.closed or bar.total is None or bar.done <= 0 or bar.started is None or bar.updated is None:
        return None
    per_item = (bar.updated - bar.started) / bar.done
    return max((bar.total - bar.done) * per_item - (now - bar.updated), 0.0)


@dataclass
class StepProgress:
    """Progress reported so far by a step of a run."""

    step: Step
    bars: dict[int, Bar] = field(default_factory=dict)
    messages: list[str] = field(default_factory=list)
    outcome: Outcome | None = None
    failed: list[str] = field(default_factory=list)
    error: str = ""


def read_progress(path: Path, offset: int) -> tuple[list[dict[str, Any]], int]:
    """Return the complete JSON lines of a progress file after byte `offset`, and the end offset."""
    try:
        with open(path, "rb") as f:
            f.seek(offset)
            written = f.read()
    except FileNotFoundError:
        return [], offset
    end = written.rfind(b"\n") + 1  # a line still being written is read next time
    lines = []
    for raw in written[:end].splitlines():
        try:
            line = json.loads(raw)
        except ValueError:  # not a progress line
            continue
        if isinstance(line, dict):
            lines.append(line)
    return lines, offset + end


def _number(value: Any) -> float | None:
    return float(value) if isinstance(value, (int, float)) else None


def _take(progress: StepProgress, line: dict[str, Any]) -> None:
    """Add one progress line to what the step has reported; a finished line gives its outcome."""
    event = line.get("event")
    if event == "message":
        progress.messages.append(str(line.get("text", "")))
    elif event == "bar" and isinstance(line.get("bar"), int):
        parent = line.get("parent")
        at = _number(line.get("time"))
        earlier = progress.bars.get(line["bar"])
        progress.bars[line["bar"]] = Bar(
            bar=line["bar"],
            parent=parent if isinstance(parent, int) else None,
            desc=str(line.get("desc") or ""),
            unit=str(line.get("unit") or ""),
            total=_number(line.get("total")),
            done=_number(line.get("done")) or 0.0,
            note=str(line.get("note") or ""),
            closed=line.get("action") == "close",
            # a bar's first line is its open line; were it missed, the first line read stands in
            started=at if earlier is None or line.get("action") == "open" else earlier.started,
            updated=at,
        )
    elif event == "finished":
        outcome = line.get("outcome")
        progress.outcome = cast(Outcome, outcome) if outcome in OUTCOMES else "failed"
        progress.failed = [str(item) for item in line.get("failed") or []]
        progress.error = str(line.get("error") or "")


def printed_error(log: Path) -> str:
    """Return the exception of the last traceback in a step's printed output, else the last line."""
    try:
        lines = log.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        return ""
    headers = [index for index, line in enumerate(lines) if line == TRACEBACK]
    if headers:
        after = lines[headers[-1] + 1 :]
        start = next((index for index, line in enumerate(after) if not line.startswith(" ")), None)
        if start is not None:
            return "\n".join(after[start:])
    return lines[-1]


def _exit_text(exit_code: int) -> str:
    if exit_code < 0:
        try:
            return f"exit code {exit_code}, {signal.Signals(-exit_code).name}"
        except ValueError:
            pass
    return f"exit code {exit_code}"


def _new_folder(parent: Path, stamp: str) -> tuple[str, Path]:
    parent.mkdir(parents=True, exist_ok=True)
    run_id, number = stamp, 1
    while True:
        try:
            (parent / run_id).mkdir()
        except FileExistsError:
            number += 1
            run_id = f"{stamp}-{number}"
        else:
            return run_id, parent / run_id


def _quiet() -> dict[str, Any]:
    """Return how to start a step program: no console window on Windows, its own session elsewhere.

    The app has no console, so on Windows each program would otherwise open one. Elsewhere, its own
    session keeps a Ctrl+C typed in the app's terminal from reaching the step, which the app stops
    through its stop file instead.
    """
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {"start_new_session": True}


class Run:
    """A run of steps in sequence, each in a subprocess. `ValueError` if `requests` is empty."""

    run_id: str
    progress: list[StepProgress]

    def __init__(
        self,
        config: str | Path,
        requests: Sequence[StepRequest],
        *,
        folder: Path | None = None,
        command: Callable[..., list[str]] | None = None,
    ) -> None:
        if not requests:
            raise ValueError("A run needs at least one step.")
        self.config = str(config)
        self.requests = list(requests)
        stamp = dt.datetime.now().strftime("%Y%m%dT%H%M%S")  # ISO's compact form, allowed in folder names
        if folder is not None:
            self.run_id, self.folder = stamp, folder
        else:
            self.run_id, self.folder = _new_folder(Path(tempfile.gettempdir()) / RUNS_FOLDER, stamp)
        self.progress = [StepProgress(request.step) for request in self.requests]
        self._command = command if command is not None else step_command
        self._current = -1  # index of the step running, or of the last one started
        self._process: subprocess.Popen[bytes] | None = None
        self._log: IO[bytes] | None = None
        self._offset = 0  # how far the running step's progress file has been read
        self._finished_line: dict[str, Any] | None = None  # kept until the program has exited
        self._stopped = False

    def _progress_file(self, index: int) -> Path:
        return self.folder / f"{self.requests[index].step.value}.jsonl"

    def _log_file(self, index: int) -> Path:
        return self.folder / f"{self.requests[index].step.value}.log"

    def _settings_file(self, index: int) -> Path:
        return self.folder / f"{self.requests[index].step.value}.settings.json"

    def _start_step(self, index: int) -> None:
        request = self.requests[index]
        progress_file, log_file, settings_file = (
            self._progress_file(index),
            self._log_file(index),
            self._settings_file(index),
        )
        for leftover in (progress_file, report.stop_path(progress_file), log_file, settings_file):
            leftover.unlink(missing_ok=True)
        self._current, self._offset, self._finished_line = index, 0, None
        argv = self._command(
            request.step,
            self.config,
            wells=request.wells,
            settings=request.settings,
            progress=progress_file,
            run=self.run_id,
            settings_file=settings_file,
        )
        # the log reads the same on every PC
        environment = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1"}
        try:
            with open(settings_file, "w", encoding="utf-8") as fh:
                json.dump(request.settings, fh, indent=2)

            self._log = open(log_file, "wb")  # noqa: SIM115
            self._process = subprocess.Popen(
                argv, stdin=subprocess.DEVNULL, stdout=self._log, stderr=subprocess.STDOUT, env=environment, **_quiet()
            )
        except OSError as error:
            self._close_log()
            self.progress[index].outcome = "failed"
            self.progress[index].error = f"{STEP_NAMES[request.step]} could not start: {error}"

    def _close_log(self) -> None:
        if self._log is not None:
            self._log.close()
            self._log = None

    def start(self) -> None:
        """Start the first step's subprocess, raising `RuntimeError` if the run has started."""
        if self._current >= 0:
            raise RuntimeError("This run has already started.")
        self.folder.mkdir(parents=True, exist_ok=True)
        self._start_step(0)

    def poll(self) -> None:
        """Read new progress lines, and start the next step when the running step ends `done`."""
        if self._process is None:
            return
        progress = self.progress[self._current]
        exit_code = self._process.poll()  # asked first, so every line it wrote is on disk when it has ended
        lines, self._offset = read_progress(self._progress_file(self._current), self._offset)
        for line in lines:
            if line.get("event") == "finished":
                self._finished_line = line  # the step still writes its run record line after this one
            else:
                _take(progress, line)
        if exit_code is None:
            return
        self._process = None
        self._close_log()
        if self._finished_line is not None:  # a step has an outcome only once its program has ended
            _take(progress, self._finished_line)
        else:  # it ended without saying how: killed, or crashed before reporting
            progress.outcome = "failed"
            printed = printed_error(self._log_file(self._current)) or PRINTED_NOTHING
            progress.error = f"{STEP_NAMES[progress.step]} ended unexpectedly ({_exit_text(exit_code)}).\n{printed}"
        # a failed or stopped step ends the run, and so does Stop
        if progress.outcome == "done" and not self._stopped and self._current + 1 < len(self.requests):
            self._start_step(self._current + 1)

    def stop(self) -> None:
        """Create the running step's stop file, and start no further step."""
        self._stopped = True
        if self._process is not None:
            report.stop_path(self._progress_file(self._current)).touch()

    @property
    def finished(self) -> bool:
        """Whether the run has started and no step's subprocess is running."""
        return self._current >= 0 and self._process is None
