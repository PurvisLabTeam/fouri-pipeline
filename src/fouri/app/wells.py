"""Save logic of the Experiment page: paths, details, and wells.

`config_to_save`, `save_details`, and `save_wells` read `experiment.json` again and replace only one
card's keys. `save_details` and `save_wells` write through `fouri.config.save_config` and return the
experiment opened again (`fouri.app.state.open_experiment`). `config_to_save` sets the results
directory in `mac_base_dir` on a PC other than Windows when `mac_base_dir` is set, else in
`base_dir`. The key is left out when `fouri.config.Experiment` resolves the same base directory
without the key. The ND2 directory and `info_exp.csv` are set under `paths` as
`fouri.experiment_setup.path_entry` gives them. With `anchor` None, the saved anchor round is kept.
`save_wells` keeps a condition column only when the column is a default condition column or has a
value in at least one well. `save_wells` fills the sample IDs through
`fouri.experiment_setup.fill_sample_ids`.
"""

from __future__ import annotations

import json
import os
import platform
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from fouri.app.state import open_experiment
from fouri.config import DEFAULT_CONDITION_COLUMNS, DEFAULT_PATHS, Experiment, save_config
from fouri.experiment_setup import (
    SAMPLE_ID,
    as_sample_id,
    blank,
    conditions_in,
    fill_sample_ids,
    in_full,
    path_entry,
    same_path,
)
from fouri.metadata import config_to_table, plate_sort_key, table_to_config

DETAILS = ("experiment_key", "experiment_name", "cell_type", "passage", "date_completed", "notes")
LISTED_TWICE = "{wells} {verb} listed twice."


def _results_key(config: dict[str, Any]) -> str:
    """Return the key Experiment reads the results directory from on this PC."""
    if platform.system() != "Windows" and (config.get("mac_base_dir") or "").strip():
        return "mac_base_dir"
    return "base_dir"


def config_to_save(exp: Experiment, *, data: str, info_file: str, results: str, anchor: int | None) -> dict[str, Any]:
    """Return the config read again, with the Experiment card's paths and anchor round set."""
    config = _read(exp)
    home = os.path.dirname(exp.config_path)
    base_dir = in_full(results, home) if results.strip() else home
    key = _results_key(config)
    config[key] = base_dir
    without = {name: value for name, value in config.items() if name != key}
    if same_path(str(Experiment(without, exp.config_path).base_dir), base_dir):
        config = without
    paths = dict(config.get("paths") or {})
    for name, value in (("data", data), ("info_file", info_file)):
        entry = path_entry(value, base_dir, DEFAULT_PATHS[name])
        if entry is None:
            paths.pop(name, None)
        else:
            paths[name] = entry
    if paths:
        config["paths"] = paths
    else:
        config.pop("paths", None)
    if anchor is not None:
        config["anchor_round"] = anchor
    return config


def wells_table(exp: Experiment) -> pd.DataFrame:
    """Return the Wells and metadata card's table, sorted by plate row, then by column."""
    wells = sorted(exp.well_list, key=plate_sort_key)
    table = config_to_table(wells, exp.well_metadata)
    table[SAMPLE_ID] = pd.Series([as_sample_id(value) for value in table[SAMPLE_ID]], index=table.index, dtype=object)
    return table


def read_saved_conditions(exp: Experiment, condition_columns: Sequence[str]) -> dict[str, tuple[str, ...]]:
    """Return each well's values in the condition columns, read again from `experiment.json`."""
    return conditions_in(_read(exp), condition_columns)


def _read(exp: Experiment) -> dict[str, Any]:
    with open(exp.config_path, encoding="utf-8") as file:
        config: dict[str, Any] = json.load(file)
    return config


def save_wells(exp: Experiment, table: pd.DataFrame, condition_columns: Sequence[str]) -> Experiment:
    """Save the wells table and condition columns, raising `ValueError` for a well listed twice."""
    twice = sorted(set(table.loc[table["well"].duplicated(), "well"]), key=plate_sort_key)
    if twice:
        raise ValueError(LISTED_TWICE.format(wells=", ".join(twice), verb="is" if len(twice) == 1 else "are"))
    config = _read(exp)
    filled = fill_sample_ids(table, condition_columns, conditions_in(config, condition_columns))
    well_list, well_metadata = table_to_config(filled)
    kept = [
        column
        for column in condition_columns
        if column in DEFAULT_CONDITION_COLUMNS or (column in filled.columns and not filled[column].map(blank).all())
    ]
    config["well_list"] = well_list
    config["well_metadata"] = well_metadata
    config["condition_columns"] = kept
    save_config(config, exp.config_path)
    return open_experiment(exp.config_path)


def save_details(exp: Experiment, details: Mapping[str, str]) -> Experiment:
    """Save the details given for the keys of `DETAILS`, each stripped except `notes`."""
    config = _read(exp)
    for key in DETAILS:
        if key in details:
            config[key] = details[key] if key == "notes" else details[key].strip()
    save_config(config, exp.config_path)
    return open_experiment(exp.config_path)
