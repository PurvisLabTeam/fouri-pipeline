"""Cells of the measured wells for the cell pages, with metadata, groups, and derived features.

`load_cells` reads the cell data files of the measured wells (the wells whose Measure cells status
is complete, `fouri.status.measured_wells`) into a `Cells`. The `Cells` is cached and shared
between calls until the config, `info_exp.csv`, or a cell data file changes. `add_groups` adds the
group columns: the metadata columns, `condition` when at least two condition columns have a value
in a well of the table, `well`, `plate row`, and `plate column`. A well's `condition` is the well's
values in those condition columns, joined by `CONDITION_JOIN`. Each group is an ordered categorical
in natural order (`fouri.metadata.natural_key`), with `BLANK` for a blank value.
`blank_as_missing` replaces `BLANK` with a missing value.
"""

from __future__ import annotations

import json
from collections.abc import Hashable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from fouri.app.names import Feature, describe
from fouri.config import Experiment
from fouri.features import add_derived_features, metadata_obs_columns
from fouri.io import cell_data_path, read_info_file
from fouri.metadata import natural_key, normalize_well
from fouri.status import measured_wells

# the groups added besides the wells' metadata
CONDITION = "condition"
WELL = "well"
PLATE_ROW = "plate row"
PLATE_COLUMN = "plate column"
CONDITION_JOIN = " · "  # between the condition columns' values: drug B · 24h
BLANK = "(blank)"

ROW_NUMBER = "Unnamed: 0"  # the row-number column older cell data files have
COVER = "_covered"


@dataclass(frozen=True)
class Cells:
    """Cells of the measured wells, with the metadata, groups, and derived features added."""

    table: pd.DataFrame
    base: pd.DataFrame
    features: dict[str, Feature]
    groups: list[str]
    measured: list[str]
    missing: list[str]
    covered: pd.Series


# the last cells read, and what they were read from
_saved: tuple[tuple[Hashable, ...], Cells] | None = None


def _modified(path: Path) -> int | None:
    try:
        return path.stat().st_mtime_ns
    except FileNotFoundError:
        return None


def _read_from(exp: Experiment) -> tuple[Hashable, ...]:
    """Return what the cells are read from: the experiment and each file's modification time."""
    return (
        exp.config_path,
        json.dumps(exp.config, sort_keys=True, default=str),
        _modified(Path(exp.info_file)),
        *(_modified(cell_data_path(exp, well)) for well in exp.well_list),
    )


def _blank(value: object) -> bool:
    return value is None or (isinstance(value, float) and pd.isna(value)) or not str(value).strip()


def _condition(meta: dict[str, object], columns: list[str]) -> str:
    """Join a well's values in the condition columns, leaving out the ones it leaves blank."""
    return CONDITION_JOIN.join(str(meta[c]).strip() for c in columns if c in meta and not _blank(meta[c]))


def _in_natural_order(values: pd.Series) -> pd.Categorical:
    blank = values.isna() | values.astype(str).str.strip().eq("")
    categories = sorted(values[~blank].unique(), key=natural_key)
    if blank.any():
        categories.append(BLANK)
    return pd.Categorical(values.where(~blank, BLANK), categories=categories, ordered=True)


def add_groups(table: pd.DataFrame, exp: Experiment) -> list[str]:
    """Add the group columns to a cell table in place and return the group names."""
    wells = table[WELL].astype(str)
    present = list(dict.fromkeys(wells))
    metadata = exp.well_metadata
    meta = {well: metadata.get(well, {}) for well in present}

    # the metadata under the names the AnnData uses (treatment_time is "treatment time")
    obs_names = dict(zip(exp.metadata_columns, metadata_obs_columns(exp), strict=True))
    for column, name in obs_names.items():
        table[name] = wells.map({well: meta[well].get(column) for well in present})
    groups: list[str] = list(obs_names.values())

    conditions = [c for c in exp.condition_columns if any(not _blank(meta[well].get(c)) for well in present)]
    if len(conditions) >= 2:
        table[CONDITION] = wells.map({well: _condition(meta[well], conditions) for well in present})
        groups.append(CONDITION)

    table[WELL] = wells
    table[PLATE_ROW] = wells.map({well: normalize_well(well)[0] for well in present})
    table[PLATE_COLUMN] = wells.map({well: str(int(normalize_well(well)[1:])) for well in present})
    groups += [WELL, PLATE_ROW, PLATE_COLUMN]
    for name in groups:
        table[name] = _in_natural_order(table[name])
    return groups


def _as_built(base: pd.DataFrame, exp: Experiment) -> pd.DataFrame:
    base = base.drop(columns=ROW_NUMBER, errors="ignore")
    text = {column: str for column in metadata_obs_columns(exp) if column != "sample_ID" and column in base}
    base = base.astype(text)
    if "sample_ID" in base:
        base["sample_ID"] = base["sample_ID"].astype("category")
    return base.copy()


def blank_as_missing(values: pd.Series) -> pd.Series:
    """Return the values as text, with the group value `BLANK` replaced by a missing value."""
    text = values.astype("string")
    return text.mask(text.eq(BLANK))


def _covered(table: pd.DataFrame) -> pd.Series:
    columns = [column for column in table.columns if str(column).endswith(COVER)]
    return table[columns].eq(True).any(axis=1)


def _load(exp: Experiment) -> Cells:
    measured, missing = measured_wells(exp)
    if not measured:
        return Cells(pd.DataFrame(), pd.DataFrame(), {}, [], measured, missing, pd.Series(dtype=bool))

    obs_names = dict(zip(exp.metadata_columns, metadata_obs_columns(exp), strict=True))
    metadata = exp.well_metadata
    frames = []
    based = []
    for well in measured:
        frame = pd.read_csv(cell_data_path(exp, well))
        meta = metadata.get(well, {})
        values = {obs_names.get(column, column): [value] * len(frame) for column, value in meta.items()}
        based.append(pd.concat([frame, pd.DataFrame(values, index=frame.index)], axis=1))
        frame = frame.drop(columns=ROW_NUMBER, errors="ignore")
        frame[WELL] = well
        frames.append(frame)
    base = _as_built(pd.concat(based, ignore_index=True), exp)
    table = pd.concat(frames, ignore_index=True)

    # add_derived_features copies the table into one block, so the columns after it add quickly
    table = add_derived_features(table, exp.derived_features)
    groups = add_groups(table, exp)

    numbers = [column for column in table.select_dtypes("number").columns if not str(column).endswith(COVER)]
    features = describe(numbers, read_info_file(exp))
    return Cells(table, base, features, groups, measured, missing, _covered(table))


def load_cells(exp: Experiment) -> Cells:
    """Return the cells of the measured wells, cached until the config or an input file changes."""
    global _saved
    read_from = _read_from(exp)
    if _saved is not None and _saved[0] == read_from:
        return _saved[1]
    cells = _load(exp)
    _saved = (read_from, cells)
    return cells
