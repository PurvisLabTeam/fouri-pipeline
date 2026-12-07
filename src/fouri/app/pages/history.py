"""The History page: the runs of the experiment's run record, newest first.

Each run read by `fouri.app.records.read_runs` is a row of the table, with the start time, the
steps, the wells, the result, the total duration of the ended steps, and the notes (e.g.,
`segmentation on the CPU`, `failed: C02`). The run going has the result `running`.
"""

from __future__ import annotations

import datetime as dt

from nicegui import ui

from fouri.app.records import RunRow, StepRow, clock_text, read_runs
from fouri.app.shell import page_frame
from fouri.app.state import STATE, run_going
from fouri.run import STEP_NAMES
from fouri.status import Step

SECTION_TITLE = "text-[1.05rem] font-semibold"
NOTES = "notes"
COLUMNS = [
    {"name": name, "label": label, "field": name, "align": "left"}
    | ({"style": "white-space: pre-wrap"} if name == NOTES else {})
    for name, label in [
        ("started", "Started"),
        ("steps", "Steps"),
        ("wells", "Wells"),
        ("result", "Result"),
        ("took", "Duration"),
        (NOTES, "Notes"),
    ]
]
HEADER_SLOT = """
<q-tr :props="props">
  <q-th auto-width />
  <q-th v-for="col in props.cols" :key="col.name" :props="props">{{ col.label }}</q-th>
</q-tr>
"""
BODY_SLOT = """
<q-tr :props="props" class="cursor-pointer" @click="props.expand = !props.expand">
  <q-td auto-width>
    <q-icon :name="props.expand ? 'expand_more' : 'chevron_right'" size="sm" />
  </q-td>
  <q-td v-for="col in props.cols" :key="col.name" :props="props">{{ col.value }}</q-td>
</q-tr>
<q-tr v-show="props.expand" :props="props">
  <q-td colspan="100%">
    <q-markup-table flat dense wrap-cells class="bg-transparent">
      <thead>
        <tr>
          <th class="text-left">Step</th>
          <th class="text-left">Result</th>
          <th class="text-left">Duration</th>
          <th class="text-left">Failed</th>
          <th class="text-left">Error</th>
        </tr>
      </thead>
      <tbody>
        <tr v-for="(step, index) in props.row.step_list" :key="index">
          <td class="text-left">{{ step.name }}</td>
          <td class="text-left">{{ step.result }}</td>
          <td class="text-left">{{ step.took }}</td>
          <td class="text-left" style="white-space: pre-wrap">{{ step.failed }}</td>
          <td class="text-left" style="white-space: pre-wrap">{{ step.error }}</td>
        </tr>
      </tbody>
    </q-markup-table>
  </q-td>
</q-tr>
"""


def _took_text(seconds: float) -> str:
    total = round(seconds)
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours} h {minutes} min"
    return f"{minutes} min {secs} s" if minutes else f"{secs} s"


def _step_cells(step: StepRow) -> dict[str, str]:
    separator = "\n" if step.name == STEP_NAMES[Step.EMBEDDING] else ", "
    return {
        "name": step.name,
        "result": step.result,
        "took": "" if step.seconds is None else _took_text(step.seconds),
        "failed": separator.join(step.failed),
        "error": step.error,
    }


def _table_row(key: int, row: RunRow) -> dict[str, object]:
    return {
        "key": key,
        "started": clock_text(dt.datetime.fromisoformat(row.started)),
        "steps": ", ".join(step.name for step in row.steps),
        "wells": ", ".join(row.wells),
        "result": row.result,
        "took": _took_text(row.seconds),
        NOTES: "\n".join(row.notes),
        "step_list": [_step_cells(step) for step in row.steps],
    }


@ui.page("/history")
def history_page() -> None:
    """Build the History page, or a link to the Experiment page with no experiment open."""
    with page_frame("History"):
        exp = STATE.experiment
        if exp is None:
            with ui.row().classes("items-center gap-1 text-sm"):
                ui.label("No experiment open.")
                ui.link("Open one on the Experiment page.", "/")
            return
        running = STATE.run.run_id if STATE.run is not None and run_going() else None
        runs = read_runs(exp, running=running)
        with ui.card().classes("w-full p-5 gap-2"):
            ui.label("Runs").classes(SECTION_TITLE)
            ui.label("Also saved in the results directory, with each run's settings and 4i Pipeline version.").classes(
                "text-sm muted"
            )
            if not runs:
                ui.label("No runs recorded yet.")
                return
            rows = [_table_row(key, row) for key, row in enumerate(runs)]
            table = ui.table(columns=COLUMNS, rows=rows, row_key="key").props("flat wrap-cells").classes("w-full")
            table.add_slot("header", HEADER_SLOT)
            table.add_slot("body", BODY_SLOT)
