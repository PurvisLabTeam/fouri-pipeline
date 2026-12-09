"""Experiment set-up shared by the Experiment page and `python -m fouri.run new`.

`new_config` returns a new experiment's config: every well with ND2 files in `well_list`, each with
`sample_ID` 1, `condition_columns` set to `DEFAULT_CONDITION_COLUMNS`, `anchor_round` 0, and the
directory's name as `experiment_key`. A directory already holding `experiment.json`, a data
directory without ND2 files for any well, and an `info_exp.csv` file that exists and cannot be read
are refused. `rounds_from_nd2` gives the rounds of a new `info_exp.csv` file. The ND2 directory and
`info_exp.csv` are set under `paths` (`path_entry`), relative to the results directory when inside
the directory, in full otherwise. A typed path without a drive or root is read against the results
directory.

A sample ID held by wells of two or more conditions (values in the condition columns) stays with
the wells whose condition is unchanged from `experiment.json` or, when none or more than one of
those conditions is unchanged, with the condition of the first well in plate order (by plate row,
then by column). A well absent from `experiment.json` counts as changed. The ID is "split off" from
the other wells: cleared, then filled. Each well without a sample ID is given, in plate order, the
ID of the first well with the same condition and an ID, else a new ID counting up from one more
than the largest integer ID in use. `imported_rows` and `import_refusal` apply and check a metadata
CSV as Import CSV on the Experiment page does.
"""

from __future__ import annotations

import os
import re
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path, PurePath
from typing import Any

import numpy as np
import pandas as pd

from fouri.app.cells import CONDITION, PLATE_COLUMN, PLATE_ROW
from fouri.config import CONFIG_NAME, DEFAULT_CONDITION_COLUMNS, DEFAULT_PATHS, Experiment
from fouri.io import nd2_metadata, read_info_file
from fouri.metadata import natural_key, plate_sort_key, to_sample_id, wells_in_data

SAMPLE_ID = "sample_ID"
ALREADY_THERE = "This directory already has an experiment.json. Open it instead."
NO_ND2 = "No ND2 files for any well in {folder}."
CANT_READ_INFO = "Can't read info_exp.csv: {reason}"
CELL_PAGE_NAMES = frozenset({"label", "included", "treatment time", CONDITION, PLATE_ROW, PLATE_COLUMN})
PAGE_NAME = '"{name}" is a name the cell pages use.'
IMPORT_ID = "Can't import: a sample ID is a positive integer, and {wells} {verb} others."
RENAME_IN_CSV = "Can't import: {problem} Rename the column in the CSV."
ROUND_DIRECTORY = re.compile(r"Round_([^_]+)_")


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
    if exp.info_file.exists():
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


def _first_nd2(folder: Path) -> Path | None:
    files = sorted(path for path in folder.iterdir() if path.is_file() and path.suffix.lower() == ".nd2")
    return files[0] if files else None


def rounds_from_nd2(data_dir: str | Path) -> pd.DataFrame:
    """Read the rounds for a new `info_exp.csv` file from the round directories of the ND2 files.

    One round is read per directory whose name contains `Round_<round>_` (e.g., `Round_R0_DNA_pRB`),
    sorted by round name with numbers by value (e.g., `R2` < `R10`). The channels of a round are
    those of the first ND2 file in the round's directory, sorted by file name. `DNA` is set under
    each channel whose name contains `DAPI`, regardless of case. Every other value is empty text.
    `fouri.io.nd2_metadata` raises `ValueError` for an ND2 file that does not contain channel
    metadata.

    Parameters
    ----------
    data_dir : str | Path
        The path to the experiment's `data` directory.

    Returns
    -------
    pd.DataFrame
        The rounds, in the layout returned by `fouri.io.read_info_file`, with one column per
        channel in the order first found. Only the `round_name` column if `data_dir` does not exist
        or does not contain any round directory.

    Notes
    -----
    A round directory without an ND2 file gives a round with every value empty.
    """
    data_dir = Path(data_dir)
    found: list[tuple[str, str, Path]] = []
    if data_dir.is_dir():
        for folder in data_dir.iterdir():
            match = ROUND_DIRECTORY.search(folder.name)
            if match and folder.is_dir():
                found.append((match.group(1), folder.name, folder))
    found.sort(key=lambda entry: (natural_key(entry[0]), natural_key(entry[1])))
    channels: list[str] = []
    rounds: list[tuple[str, list[str]]] = []
    for round_name, _, folder in found:
        first = _first_nd2(folder)
        names = [channel.name for channel in nd2_metadata(first).channels] if first is not None else []
        rounds.append((round_name, names))
        channels.extend(name for name in names if name not in channels)
    rows = [
        {
            "round_name": round_name,
            **{channel: "DNA" if channel in names and "dapi" in channel.casefold() else "" for channel in channels},
        }
        for round_name, names in rounds
    ]
    return pd.DataFrame(rows, columns=["round_name", *channels])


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


def conditions_in(config: Mapping[str, Any], condition_columns: Sequence[str]) -> dict[str, tuple[str, ...]]:
    """Return each well's values in the condition columns of a config, with blank values as `""`."""
    metadata = config.get("well_metadata") or {}
    return {
        str(well): tuple(
            "" if blank(entry.get(column)) else str(entry.get(column)).strip() for column in condition_columns
        )
        for well, entry in metadata.items()
    }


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


def whole_id(value: object) -> int | None:
    """Return `value` as an int, or None when `value` is not a whole number above 0 in digits."""
    text = str(value).strip()
    return int(text) if text.isascii() and text.isdigit() and int(text) > 0 else None


def _and(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def import_refusal(table: pd.DataFrame, columns: Collection[str]) -> str | None:
    """Return the refusal of Import CSV for a metadata table, or None when the table is accepted.

    A column named as a column of the cell pages (`CELL_PAGE_NAMES`) is refused first, other than
    `well`, `sample_ID`, and the columns in `columns`. The message is `RENAME_IN_CSV` for the first
    such column. A sample ID that is neither blank nor a whole number above 0 is refused next. The
    message is `IMPORT_ID`, naming the wells sorted by plate row, then by column.

    Parameters
    ----------
    table : pd.DataFrame
        The metadata table, as returned by `fouri.metadata.read_metadata_table`.
    columns : Collection[str]
        The metadata columns already in the experiment.

    Returns
    -------
    str | None
        The message of the refusal. None if the table is accepted.
    """
    for column in (str(column) for column in table.columns):
        if column not in ("well", SAMPLE_ID) and column not in columns and column in CELL_PAGE_NAMES:
            return RENAME_IN_CSV.format(problem=PAGE_NAME.format(name=column))
    if SAMPLE_ID not in table.columns:
        return None
    bad = sorted(
        {
            str(well)
            for well, value in zip(table["well"], table[SAMPLE_ID], strict=True)
            if not blank(value) and whole_id(value) is None
        },
        key=plate_sort_key,
    )
    if not bad:
        return None
    return IMPORT_ID.format(wells=_and(bad), verb="has" if len(bad) == 1 else "have")
