"""The frame shared by every page of the app: the header and the page list on the left.

`page_frame` builds the frame around a page's content, with the version line at the foot of the
page list, the notification of the last update's outcome, and the question offering a newer
release. `running_line` returns the header's line for the running step. `empty_state` shows above a
cell page the wells not measured yet and the wells whose cell data has unrecognized or missing
columns.
"""

from __future__ import annotations

import importlib.metadata
import os
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nicegui import app, ui
from nicegui.events import ValueChangeEventArguments

from fouri.app.runner import Run
from fouri.app.state import CLONE, POLL_SECONDS, STATE, run_going
from fouri.app.theme import apply_theme
from fouri.app.updates import OUTCOME_NAME, Offer
from fouri.config import Experiment
from fouri.io import app_data_dir
from fouri.run import STEP_NAMES
from fouri.update import REPOSITORY, start_update

if TYPE_CHECKING:
    from fouri.app.cells import Cells

VERSION_LINE = f"fouri-pipeline v{importlib.metadata.version('fouri-pipeline')}"
UPDATE_TITLE = "Update available"
UPDATE_LINE = "A new version of fouri-pipeline ({newest}) is available."
UPDATE_CURRENT = "Current version: {installed}."
UPDATE_WAITS = "Cannot update while a run is in progress."
UPDATED = "Updated from {source} to {target}."
CURRENT = "Already at {target}, the newest release."
NOT_STARTED = "Update not started: {reason}."
UNRECOGNIZED = (
    "Unrecognized column format for the cell data tables of wells {wells}. "
    "Run Measure cells on these wells with Overwrite."
)

# address, name in the list, Material icon
PAGES = [
    ("/", "Experiment", "science"),
    ("/run", "Run", "play_circle"),
    ("/status", "Status", "grid_view"),
    ("/review", "Review in napari", "visibility"),
    ("/explore", "Explore", "scatter_plot"),
    ("/filters", "Filters", "filter_alt"),
    ("/labels", "Labels & gates", "label"),
    ("/batch", "Batch effects", "compare_arrows"),
    ("/embedding", "Embedding", "bubble_chart"),
    ("/export", "Export", "download"),
    ("/models", "Models", "model_training"),
    ("/history", "History", "history"),
]


def _experiment_name(experiment: Experiment | None) -> str:
    if experiment is None:
        return "No experiment open"
    return experiment.name or experiment.key or Path(experiment.config_path).parent.name


def _mode_icon(dark: bool) -> str:
    return "light_mode" if dark else "dark_mode"


def running_line(run: Run | None) -> str:
    """Return the line for the running step (e.g., `Step 2 of 4: Segment nuclei`), else empty."""
    if run is None or run.finished:
        return ""
    for position, progress in enumerate(run.progress, start=1):
        if progress.outcome is None:
            return f"Step {position} of {len(run.progress)}: {STEP_NAMES[progress.step]}"
    return ""


@contextmanager
def page_frame(title: str) -> Generator[None]:
    """Build the page frame, `title` marked current, and yield in the content column."""
    apply_theme()
    # each page opens in the mode chosen last, and a change is kept for the pages opened after it
    dark_mode = ui.dark_mode().bind_value(STATE, "dark")
    with ui.header().classes("items-center px-5 py-2 gap-3"):
        ui.html('<div class="brand">4i</div>', sanitize=False)
        with ui.column().classes("gap-0"):
            ui.label("4i pipeline").classes("font-semibold leading-tight")
            ui.label().classes("text-xs muted leading-tight").bind_text_from(
                STATE, "experiment", backward=_experiment_name
            )
        ui.space()
        ui.label().classes("text-sm font-medium").style("color: var(--c-primary)").bind_text_from(
            STATE, "run", backward=running_line
        )
        ui.button(on_click=dark_mode.toggle).props("flat round").bind_icon_from(
            STATE, "dark", backward=_mode_icon
        ).tooltip("Light / dark")
    with ui.left_drawer(value=True).props("width=230").classes("px-3 py-4"):
        for path, name, icon in PAGES:
            with ui.link(target=path).classes("no-underline w-full"):
                active = " active" if name == title else ""
                with ui.row().classes("nav-item items-center gap-3 px-3 py-2 w-full" + active):
                    ui.icon(icon).classes("text-lg")
                    ui.label(name)
        ui.space()
        ui.label(VERSION_LINE).classes("text-xs muted px-3")
    if STATE.outcome is not None:
        _notify_outcome(STATE.outcome)
        STATE.outcome = None
    _watch_offer()
    with ui.column().classes("w-full p-6 gap-4"):
        yield


def _notify_outcome(outcome: dict[str, str]) -> None:
    source, target = outcome["from"], outcome["to"]
    if outcome["outcome"] == "updated":
        ui.notify(UPDATED.format(source=source, target=target), type="positive")
    elif outcome["outcome"] == "current":
        ui.notify(CURRENT.format(target=target), type="info")
    elif outcome["error"]:
        ui.notify(outcome["error"], type="negative", timeout=0, close_button="Close")


def _watch_offer() -> None:
    def check() -> None:
        if STATE.offer_answered:
            timer.cancel()
        elif STATE.offer is not None:
            timer.cancel()
            _ask_update(STATE.offer)

    timer = ui.timer(1.0, check)


def _ask_update(offer: Offer) -> None:
    with ui.dialog() as dialog, ui.card().classes("p-5 gap-3 max-w-lg"):
        ui.label(UPDATE_TITLE).classes("text-[1.05rem] font-semibold")
        with ui.column().classes("gap-0"):
            ui.label(UPDATE_LINE.format(newest=offer.newest)).classes("text-sm")
            ui.label(UPDATE_CURRENT.format(installed=offer.installed)).classes("text-sm")
        ui.link("Release notes", f"{REPOSITORY}/releases/tag/{offer.newest}", new_tab=True).classes("text-sm")
        with ui.row().classes("w-full justify-end gap-2"):
            ui.button("Not now", on_click=dialog.close).props("flat")
            with ui.element("div"):
                update = ui.button("Update", on_click=_update_now)
                waits = ui.tooltip(UPDATE_WAITS).props("no-parent-event")

        def follow() -> None:
            going = run_going()
            if update.enabled == going:
                update.set_enabled(not going)
                if going:
                    waits.props(remove="no-parent-event")
                else:
                    waits.props("no-parent-event")

        follow()
        ui.timer(POLL_SECONDS, follow)
    dialog.on_value_change(_answered)
    dialog.open()


def _answered(event: ValueChangeEventArguments[Any]) -> None:
    if not event.value:
        STATE.offer_answered = True


def _update_now() -> None:
    if run_going():
        return
    try:
        start_update(CLONE, wait_for=os.getpid(), report=app_data_dir() / OUTCOME_NAME, reopen=True)
    except OSError as error:
        reason = f"{error.strerror}: {error.filename}" if error.strerror and error.filename else str(error)
        ui.notify(NOT_STARTED.format(reason=reason.rstrip(".")), type="negative")
        return
    STATE.offer_answered = True
    app.native.main_window = None
    app.shutdown()


def _missing_line(cells: Cells) -> str:
    """Return the line a cell page shows above its content; nothing when every well is measured."""
    if not cells.measured or not (cells.missing or cells.unrecognized):
        return ""
    wells = len(cells.measured) + len(cells.missing) + len(cells.unrecognized)
    parts = [f"Showing {len(cells.measured)} of {wells} wells."]
    if cells.missing:
        parts.append(f"Not measured yet: {', '.join(cells.missing)}.")
    if cells.unrecognized:
        parts.append(
            f"Cell data with unrecognized or missing columns: {', '.join(cells.unrecognized)} "
            "(run Measure cells with Overwrite)."
        )
    return " ".join(parts)


def empty_state(cells: Cells) -> None:
    """Show a card when no well is measured, else a line naming the wells not measured yet."""
    if not cells.measured:
        with ui.card().classes("p-8 items-center gap-3 max-w-xl mx-auto mt-10"):
            ui.icon("hourglass_empty").classes("text-5xl muted")
            ui.label("No cells measured yet").classes("text-[1.05rem] font-semibold")
            if cells.unrecognized:
                line = UNRECOGNIZED.format(wells=", ".join(cells.unrecognized))
            else:
                line = "Run Measure cells on at least one well to plot cells here."
            ui.label(line).classes("text-sm muted text-center")
            ui.button("Go to Run", icon="play_circle", on_click=lambda: ui.navigate.to("/run"))
        return
    line = _missing_line(cells)
    if line:
        with ui.row().classes("items-center gap-2 text-sm muted"):
            ui.icon("info")
            ui.label(line)
