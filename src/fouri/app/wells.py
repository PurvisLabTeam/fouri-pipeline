"""Save logic of the Experiment page: new experiments, paths, details, wells, and sample IDs.

`new_config` returns a new experiment's config: every well with ND2 files in `well_list`, each with
`sample_ID` 1, `condition_columns` set to `DEFAULT_CONDITION_COLUMNS`, `anchor_round` 0, and the
directory's name as `experiment_key`. A directory already holding `experiment.json`, a data
directory without ND2 files for any well, and an unreadable `info_exp.csv` are refused.
`config_to_save`, `save_details`, and `save_wells` read `experiment.json` again and replace only one
card's keys. `save_details` and `save_wells` write through `fouri.config.save_config` and return the
experiment opened again (`fouri.app.state.open_experiment`). `config_to_save` sets the results
directory in `mac_base_dir` on a PC other than Windows when `mac_base_dir` is set, else in
`base_dir`. The key is left out when `fouri.config.Experiment` resolves the same base directory
without the key. The ND2 directory and `info_exp.csv` are set under `paths` (`path_entry`), relative
to the results directory when inside the directory, in full otherwise. A typed path without a drive
or root is read against the results directory. With `anchor` None, the saved anchor round is kept.
`save_wells` keeps a condition column only when the column is a default condition column or has a
value in at least one well. A sample ID held by wells of two or more conditions (values in the
condition columns) stays with the wells whose condition is unchanged from `experiment.json` or, when
none or more than one of those conditions is unchanged, with the condition of the first well in
plate order (by plate row, then by column). A well absent from `experiment.json` counts as changed.
The ID is "split off" from the other wells: cleared, then filled. Each well without a sample ID is
given, in plate order, the ID of the first well with the same condition and an ID, else a new ID
counting up from one more than the largest integer ID in use.
"""

from __future__ import annotations

import json
import os
import platform
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePath
from typing import Any

import numpy as np
import pandas as pd

from fouri.app.state import open_experiment
from fouri.config import CONFIG_NAME, DEFAULT_CONDITION_COLUMNS, DEFAULT_PATHS, Experiment, save_config
from fouri.io import read_info_file
from fouri.metadata import config_to_table, plate_sort_key, table_to_config, to_sample_id, wells_in_data

SAMPLE_ID = "sample_ID"
DETAILS = ("experiment_key", "experiment_name", "cell_type", "passage", "date_completed", "notes")
ALREADY_THERE = "This directory already has an experiment.json. Open it instead."
NO_ND2 = "No ND2 files for any well in {folder}."
CANT_READ_INFO = "Can't read info_exp.csv: {reason}"
LISTED_TWICE = "{wells} {verb} listed twice."


def same_path(first: str, second: str) -> bool:
    """Return whether two paths are the same once normalized, regardless of case on Windows."""
    return os.path.normcase(os.path.normpath(first)) == os.path.normcase(os.path.normpath(second))


def in_full(value: str, base: str) -> str:
    """Return a typed path normalized, `~` expanded, read against `base` without a drive or root."""
    path = os.path.expanduser(value.strip())
    pure = PurePath(path)
    return os.path.normpath(path if pure.drive or pure.root else os.path.join(base, path))


def _inside(path: str, folder: str) -> bool:
    try:
        return same_path(os.path.commonpath([path, folder]), folder)
    except ValueError:
        return False


def path_entry(value: str, base_dir: str, default: str) -> str | None:
    """Return the `paths` entry for a typed path, or None when blank or `default` in `base_dir`."""
    if not value.strip():
        return None
    path = in_full(value, base_dir)
    if same_path(path, os.path.join(base_dir, default)):
        return None
    if _inside(path, base_dir):
        return PurePath(os.path.relpath(path, base_dir)).as_posix()
    return path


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


def _reason(error: Exception) -> str:
    if isinstance(error, OSError) and error.strerror:
        return f"{error.strerror}: {error.filename}" if error.filename else error.strerror
    return str(error).rstrip(".")


def new_config(folder: Path, *, data: str, info_file: str) -> dict[str, Any]:
    """Return a new experiment's config for `folder`, raising `ValueError` if refused."""
    base_dir = os.path.normpath(folder)
    config_path = os.path.join(base_dir, CONFIG_NAME)
    if os.path.exists(config_path):
        raise ValueError(ALREADY_THERE)
    paths: dict[str, str] = {}
    for name, value in (("data", data), ("info_file", info_file)):
        entry = path_entry(value, base_dir, DEFAULT_PATHS[name])
        if entry is not None:
            paths[name] = entry
    key = Path(base_dir).name
    exp = Experiment({"paths": paths}, config_path)
    wells = wells_in_data(exp.data_dir)
    if not wells:
        raise ValueError(NO_ND2.format(folder=exp.data_dir))
    try:
        read_info_file(exp)
    except (OSError, ValueError) as error:
        raise ValueError(CANT_READ_INFO.format(reason=_reason(error))) from error
    config: dict[str, Any] = {
        "experiment_key": key,
        "well_list": wells,
        "well_metadata": {well: {SAMPLE_ID: 1} for well in wells},
        "condition_columns": list(DEFAULT_CONDITION_COLUMNS),
    }
    if paths:
        config["paths"] = paths
    config["anchor_round"] = 0
    return config


def blank(value: object) -> bool:
    """Return whether a value is blank: None, a float NaN, or empty or whitespace-only text."""
    return value is None or (isinstance(value, float) and pd.isna(value)) or not str(value).strip()


def as_sample_id(value: object) -> object:
    """Return a table value as a sample ID (`fouri.metadata.to_sample_id`), or `""` when blank."""
    if blank(value):
        return ""
    if isinstance(value, np.generic):
        value = value.item()
    return to_sample_id(value)


def wells_table(exp: Experiment) -> pd.DataFrame:
    """Return the Wells and metadata card's table, sorted by plate row, then by column."""
    wells = sorted(exp.well_list, key=plate_sort_key)
    table = config_to_table(wells, exp.well_metadata)
    table[SAMPLE_ID] = pd.Series([as_sample_id(value) for value in table[SAMPLE_ID]], index=table.index, dtype=object)
    return table


def _condition(row: pd.Series, columns: list[str]) -> tuple[str, ...]:
    return tuple("" if blank(row[column]) else str(row[column]).strip() for column in columns)


def _ids_and_conditions(
    table: pd.DataFrame, condition_columns: Sequence[str]
) -> tuple[list[object], list[tuple[str, ...]], list[int]]:
    columns = [column for column in condition_columns if column in table.columns]
    given = table[SAMPLE_ID] if SAMPLE_ID in table.columns else pd.Series("", index=table.index)
    ids: list[object] = [as_sample_id(value) for value in given]
    conditions = [_condition(row, columns) for _, row in table.iterrows()]
    wells = table["well"].tolist()
    order = sorted(range(len(wells)), key=lambda index: plate_sort_key(wells[index]))
    return ids, conditions, order


def _unchanged(
    table: pd.DataFrame, conditions: list[tuple[str, ...]], saved_conditions: Mapping[str, tuple[str, ...]]
) -> list[bool]:
    wells = [str(well) for well in table["well"]]
    return [saved_conditions.get(well) == condition for well, condition in zip(wells, conditions, strict=True)]


def _split_off(
    ids: list[object], conditions: list[tuple[str, ...]], order: list[int], unchanged: list[bool]
) -> list[int]:
    holders: dict[object, list[int]] = {}
    for index in order:
        if ids[index] != "":
            holders.setdefault(ids[index], []).append(index)
    split: list[int] = []
    for indices in holders.values():
        held = list(dict.fromkeys(conditions[index] for index in indices))
        if len(held) < 2:
            continue
        kept = list(dict.fromkeys(conditions[index] for index in indices if unchanged[index]))
        keeper = kept[0] if len(kept) == 1 else held[0]
        split.extend(index for index in indices if conditions[index] != keeper)
    place = {index: position for position, index in enumerate(order)}
    return sorted(split, key=place.__getitem__)


def _conditions_in(config: Mapping[str, Any], condition_columns: Sequence[str]) -> dict[str, tuple[str, ...]]:
    metadata = config.get("well_metadata") or {}
    return {
        str(well): tuple(
            "" if blank(entry.get(column)) else str(entry.get(column)).strip() for column in condition_columns
        )
        for well, entry in metadata.items()
    }


def read_saved_conditions(exp: Experiment, condition_columns: Sequence[str]) -> dict[str, tuple[str, ...]]:
    """Return each well's values in the condition columns, read again from `experiment.json`."""
    return _conditions_in(_read(exp), condition_columns)


def split_wells(
    table: pd.DataFrame, condition_columns: Sequence[str], saved_conditions: Mapping[str, tuple[str, ...]]
) -> list[str]:
    """Return the wells whose sample ID is split off on Save, in plate order."""
    ids, conditions, order = _ids_and_conditions(table, condition_columns)
    wells = table["well"].tolist()
    unchanged = _unchanged(table, conditions, saved_conditions)
    return [str(wells[index]) for index in _split_off(ids, conditions, order, unchanged)]


def fill_sample_ids(
    table: pd.DataFrame, condition_columns: Sequence[str], saved_conditions: Mapping[str, tuple[str, ...]]
) -> pd.DataFrame:
    """Return a copy of the table with split-off sample IDs cleared and blank sample IDs filled."""
    filled = table.copy()
    if SAMPLE_ID not in filled.columns:
        filled[SAMPLE_ID] = ""
    ids, conditions, order = _ids_and_conditions(filled, condition_columns)
    unchanged = _unchanged(filled, conditions, saved_conditions)
    for index in _split_off(ids, conditions, order, unchanged):
        ids[index] = ""
    first: dict[tuple[str, ...], object] = {}
    for index in order:
        if ids[index] != "":
            first.setdefault(conditions[index], ids[index])
    numbers = [value for value in ids if isinstance(value, int) and not isinstance(value, bool)]
    next_id = max(numbers, default=0) + 1
    for index in order:
        if ids[index] == "":
            if conditions[index] not in first:
                first[conditions[index]] = next_id
                next_id += 1
            ids[index] = first[conditions[index]]
    filled[SAMPLE_ID] = pd.Series(ids, index=filled.index, dtype=object)
    return filled


def imported_rows(
    rows: Sequence[Mapping[str, Any]],
    kept: Mapping[str, Mapping[str, Any]],
    imported: pd.DataFrame,
    columns: Sequence[str],
) -> list[dict[str, Any]]:
    """Return `rows` with the columns of `imported` replaced for the wells listed in `imported`."""
    given = [str(column) for column in imported.columns]
    listed = list(dict.fromkeys(str(well) for well in imported["well"]))
    replaced: list[dict[str, Any]] = []
    for well in listed:
        existing = next((row for row in rows if row["well"] == well), None)
        start: dict[str, Any] = dict(existing or kept.get(well) or {"well": well, SAMPLE_ID: ""})
        for column in columns:
            start.setdefault(column, "")
        for _, line in imported[imported["well"] == well].iterrows():
            row = dict(start)
            for column in given:
                if column == SAMPLE_ID:
                    row[SAMPLE_ID] = as_sample_id(line[column])
                elif column != "well":
                    row[column] = line[column]
            replaced.append(row)
    listed_set = set(listed)
    return [dict(row) for row in rows if row["well"] not in listed_set] + replaced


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
    filled = fill_sample_ids(table, condition_columns, _conditions_in(config, condition_columns))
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
