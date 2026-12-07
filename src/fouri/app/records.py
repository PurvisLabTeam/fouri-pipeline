"""Runs and step settings read from the run record, and the app's date and time format.

`read_runs` groups the lines of the run record (`fouri.run`) into runs for the History page.
`done_settings` returns the settings of each run of a step with the outcome `done`. `clock_text`
formats a date and time. `read_runs` and `done_settings` pass over a line that is not in the layout
given in `fouri.run`, or that names a well that is not valid.
"""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from typing import Any, Literal

from fouri.config import Experiment
from fouri.io import run_record_path
from fouri.metadata import normalize_well, plate_sort_key
from fouri.run import STEP_NAMES
from fouri.status import Step

Result = Literal["done", "failed", "stopped", "running", "did not finish"]
EVENTS = ("started", "ended")
STEPS = {step.value for step in Step}
CPU_NOTE = "segmentation on the CPU"


@dataclass(frozen=True)
class StepRow:
    """A step of a run as listed under the run in the History page."""

    name: str
    result: Result
    seconds: float | None
    failed: list[str]
    error: str


@dataclass(frozen=True)
class RunRow:
    """A run read from the run record, as listed on the History page."""

    run: str | None
    started: str
    steps: list[StepRow]
    wells: list[str]
    result: Result
    seconds: float
    notes: list[str]


@dataclass
class _StepLines:
    step: str
    pc: Any
    user: Any
    started: dict[str, Any] | None = None
    ended: dict[str, Any] | None = None


def _parse(text: str) -> dict[str, Any] | None:
    try:
        line = json.loads(text)
    except ValueError:
        return None
    if not isinstance(line, dict) or line.get("event") not in EVENTS or line.get("step") not in STEPS:
        return None
    try:
        dt.datetime.fromisoformat(str(line.get("time")))
    except ValueError:
        return None
    run = line.get("run")
    if run is not None and not isinstance(run, str):
        return None
    if not _well_names(line.get("wells")):
        return None
    return line


def _well_names(wells: object) -> bool:
    if wells is None:
        return True
    if not isinstance(wells, list):
        return False
    try:
        for well in wells:
            normalize_well(well)
    except ValueError:
        return False
    return True


def _read_lines(exp: Experiment) -> list[dict[str, Any]]:
    path = run_record_path(exp)
    if not path.exists():
        return []
    with open(path, encoding="utf-8", errors="replace") as f:
        parsed = (_parse(text) for text in f if text.strip())
        return [line for line in parsed if line is not None]


def _open_match(candidates: list[_StepLines], line: dict[str, Any]) -> _StepLines | None:
    for lines in reversed(candidates):
        if lines.ended is None and (lines.step, lines.pc, lines.user) == (
            line["step"],
            line.get("pc"),
            line.get("user"),
        ):
            return lines
    return None


def _group(record: list[dict[str, Any]]) -> list[tuple[str | None, list[_StepLines]]]:
    runs: list[tuple[str | None, list[_StepLines]]] = []
    by_id: dict[str, list[_StepLines]] = {}
    unnamed: list[_StepLines] = []
    for line in record:
        run = line.get("run")
        candidates = by_id.get(run, []) if run is not None else unnamed
        match = _open_match(candidates, line) if line["event"] == "ended" else None
        if match is not None:
            match.ended = line
            continue
        lines = _StepLines(line["step"], line.get("pc"), line.get("user"))
        if line["event"] == "started":
            lines.started = line
        else:
            lines.ended = line
        if run is None:
            unnamed.append(lines)
            runs.append((None, [lines]))
        elif run in by_id:
            by_id[run].append(lines)
        else:
            by_id[run] = [lines]
            runs.append((run, by_id[run]))
    return runs


def _start(steps: list[_StepLines]) -> str:
    starts = [str(lines.started["time"]) for lines in steps if lines.started is not None]
    if starts:
        return min(starts)
    ends = []
    for lines in steps:
        assert lines.ended is not None
        seconds = _seconds(lines.ended)
        moment = dt.datetime.fromisoformat(str(lines.ended["time"])) - dt.timedelta(seconds=seconds)
        ends.append(moment.isoformat(timespec="seconds"))
    return min(ends)


def _seconds(line: dict[str, Any]) -> float:
    value = line.get("seconds")
    return float(value) if isinstance(value, int | float) and not isinstance(value, bool) else 0.0


def _first(lines: _StepLines) -> dict[str, Any]:
    line = lines.started if lines.started is not None else lines.ended
    assert line is not None
    return line


def _wells(steps: list[_StepLines]) -> list[str]:
    wells: set[str] = set()
    for lines in steps:
        listed = _first(lines).get("wells")
        if isinstance(listed, list):
            wells.update(str(well) for well in listed)
    return sorted(wells, key=plate_sort_key)


def _step_row(lines: _StepLines, run: str | None, running: str | None) -> StepRow:
    name = STEP_NAMES[Step(lines.step)]
    if lines.ended is None:
        result: Result = "running" if run is not None and run == running else "did not finish"
        return StepRow(name=name, result=result, seconds=None, failed=[], error="")
    outcome = lines.ended.get("outcome")
    listed = lines.ended.get("failed")
    error = lines.ended.get("error")
    return StepRow(
        name=name,
        result="failed" if outcome == "failed" else "stopped" if outcome == "stopped" else "done",
        seconds=_seconds(lines.ended),
        failed=[str(item) for item in listed] if isinstance(listed, list) else [],
        error=error if isinstance(error, str) else "",
    )


def _result(steps: list[StepRow]) -> Result:
    results = {step.result for step in steps}
    order: tuple[Result, ...] = ("failed", "stopped", "running", "did not finish")
    return next((result for result in order if result in results), "done")


def _on_cpu(lines: _StepLines) -> bool:
    settings = _first(lines).get("settings")
    return lines.step == Step.SEGMENT.value and isinstance(settings, dict) and settings.get("allow_cpu") is True


def _table_setting(lines: _StepLines, key: str) -> list[str]:
    settings = _first(lines).get("settings")
    if lines.step != Step.TABLE.value or not isinstance(settings, dict):
        return []
    names = settings.get(key)
    return [str(name) for name in names] if isinstance(names, list) else []


def _applied(steps: list[_StepLines], key: str) -> list[str]:
    applied: list[str] = []
    for lines in steps:
        for name in _table_setting(lines, key):
            if name not in applied:
                applied.append(name)
    return applied


def _failed_note(steps: list[_StepLines]) -> str | None:
    failed: list[str] = []
    keys = False
    for lines in steps:
        listed = lines.ended.get("failed") if lines.ended is not None else None
        for item in listed if isinstance(listed, list) else []:
            keys = keys or lines.step == Step.EMBEDDING.value
            if str(item) not in failed:
                failed.append(str(item))
    if not failed:
        return None
    return "\n".join(["failed:", *failed]) if keys else f"failed: {', '.join(failed)}"


def _notes(steps: list[_StepLines]) -> list[str]:
    notes = [CPU_NOTE] if any(_on_cpu(lines) for lines in steps) else []
    filters = _applied(steps, "filters")
    if filters:
        notes.append(f"filters: {', '.join(filters)}")
    labels = _applied(steps, "labels")
    if labels:
        notes.append(f"labels: {', '.join(labels)}")
    failed = _failed_note(steps)
    if failed is not None:
        notes.append(failed)
    return notes


def clock_text(moment: dt.datetime) -> str:
    """Return a date and time as text with a 12-hour clock (e.g., `2026-11-18 3:05 PM`)."""
    return f"{moment:%Y-%m-%d} {moment.hour % 12 or 12}:{moment.minute:02d} {'AM' if moment.hour < 12 else 'PM'}"


def done_settings(exp: Experiment, step: Step) -> list[dict[str, Any]]:
    """Return the settings of each run of a step with the outcome `done`, in run record order."""
    return [
        dict(line["settings"])
        for line in _read_lines(exp)
        if line["event"] == "ended"
        and line["step"] == step.value
        and line.get("outcome") == "done"
        and isinstance(line.get("settings"), dict)
    ]


def read_runs(exp: Experiment, *, running: str | None = None) -> list[RunRow]:
    """Read the runs of the run record, newest first, `running` being the id of the run going."""
    rows = []
    for run, steps in _group(_read_lines(exp)):
        step_rows = [_step_row(lines, run, running) for lines in steps]
        rows.append(
            RunRow(
                run=run,
                started=_start(steps),
                steps=step_rows,
                wells=_wells(steps),
                result=_result(step_rows),
                seconds=round(sum((_seconds(lines.ended) for lines in steps if lines.ended is not None), 0.0), 1),
                notes=_notes(steps),
            )
        )
    order = sorted(range(len(rows)), key=lambda index: (rows[index].started, index), reverse=True)
    return [rows[index] for index in order]
