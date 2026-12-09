"""State shared by the app's pages: the open experiment, the color mode, the GPU, and the run.

`STATE` is the single `AppState` of the app process, shared by every browser tab.
`open_experiment` and `reopen_last` set the open experiment. `find_gpu` checks for a CUDA GPU.
`find_update` checks for a newer release. `poll_run` and `stop_run` act on the run going.
`save_app_value` writes a single key under `app` in the `experiment.json` file. `kept_choices`
returns the choices kept in memory for a page. `open_experiment` empties the kept choices of every
page when a different `experiment.json` file is opened.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from nicegui import app

from fouri.app.gpu import check_gpu
from fouri.app.runner import Run
from fouri.app.updates import Offer, find_offer
from fouri.config import Experiment, load_config, save_config

LAST_EXPERIMENT = "last_experiment"  # key in NiceGUI's general storage, kept in the user's own app-data
POLL_SECONDS = 0.25  # how often the run's progress is read
APP_NOT_READ = "experiment.json's app entry can't be read; nothing was saved."
CLONE = Path(__file__).resolve().parents[3]


@dataclass
class AppState:
    """State shared by every page of the app, held in `STATE`."""

    experiment: Experiment | None = None
    dark: bool = False
    run: Run | None = None  # the run going, or the last one that ended
    gpu: str | None = None  # the GPU's name; None when none was found
    checking_gpu: bool = True  # the check made when the app opens has not answered yet
    kept: dict[str, dict[str, Any]] = field(default_factory=dict)
    offer: Offer | None = None
    offer_answered: bool = False
    outcome: dict[str, str] | None = None


STATE = AppState()


async def find_gpu() -> None:
    """Set `STATE.gpu` from `check_gpu`, with `STATE.checking_gpu` true until the check ends."""
    STATE.checking_gpu = True
    try:
        STATE.gpu = await check_gpu()
    finally:
        STATE.checking_gpu = False


async def find_update() -> None:
    """Set `STATE.offer` from `find_offer` on the clone holding `fouri`."""
    STATE.offer = await find_offer(CLONE)


def run_going() -> bool:
    """Return whether a run is going: `STATE.run` set and not finished."""
    return STATE.run is not None and not STATE.run.finished


def poll_run() -> None:
    """Poll the run going through `Run.poll`, called every `POLL_SECONDS` by the app's timer."""
    if STATE.run is not None and not STATE.run.finished:
        STATE.run.poll()


def stop_run() -> None:
    """Stop the run going through `Run.stop`, when a run is going."""
    if STATE.run is not None and not STATE.run.finished:
        STATE.run.stop()


def open_experiment(path: str | Path) -> Experiment:
    """Open the experiment at `path` in the app, and record the config path for `reopen_last`."""
    experiment = load_config(path, announce=False)
    if STATE.experiment is None or str(STATE.experiment.config_path) != str(experiment.config_path):
        STATE.kept.clear()
    STATE.experiment = experiment
    app.storage.general[LAST_EXPERIMENT] = str(experiment.config_path)
    return experiment


def save_app_value(exp: Experiment, key: str, value: Any) -> Experiment:
    """Save `value` as the config's `app.<key>`, raising `ValueError` if `app` is not a dict."""
    with open(exp.config_path, encoding="utf-8") as file:
        config = json.load(file)
    app_value = config.get("app")
    if app_value is not None and not isinstance(app_value, dict):
        raise ValueError(APP_NOT_READ)
    config["app"] = {**(app_value or {}), key: value}
    save_config(config, exp.config_path)
    return open_experiment(exp.config_path)


def kept_choices(page: str) -> dict[str, Any]:
    """Return the dict of choices kept for a page (e.g., `run`), created empty when absent."""
    return STATE.kept.setdefault(page, {})


def reopen_last() -> Experiment | None:
    """Open the last opened experiment, or return None when no existing file is recorded."""
    last = app.storage.general.get(LAST_EXPERIMENT)
    if not last or not Path(last).is_file():
        return None
    return open_experiment(last)
