"""Construction of the AnnData cell table for the Build cell table step.

`build_adata` builds the AnnData from the cell table and writes the `fullest_df.csv` and
`standard_adata.h5ad` files. `is_current_subsample` and `check_subsample` compare the cell table id
saved in a subsample with the id of the current cell table.

Notes
-----
The `standard_adata.h5ad` file has one observation per cell of the `fullest_df.csv` file, in row
order, named `C_0`, `C_1`, and so on:

- `.obs`: the columns `label`, `well`, `included`, the label columns (`fouri.labels`), the well
  metadata columns (`fouri.features.metadata_obs_columns`), then the columns in `POSITION_COLUMNS`,
  each when present in the cell table.
- `.X`: the z-score of each feature for each cell, as computed by `build_adata`.
- `.var`: one row per feature, indexed by the feature name. `kind` is `channel` for a channel
  feature, `derived` for a derived feature (`Experiment.derived_features`), and `shape` for the
  remaining features. A channel feature is named `<prefix>_<measure>`, `<prefix>` built by
  `fouri.metadata.feature_prefix` from the round name and the signal, `<measure>` one of
  `fouri.features.MEASURES`. For a channel feature, `round`, `signal`, and `measure` are the round
  name, the signal, and the measure. The columns in `CHANNEL_COLUMNS` are the channel's values in
  the round tables. A value that differs between the wells' round tables is empty. The columns
  `round`, `signal`, `measure`, and those in `CHANNEL_COLUMNS` are empty for the remaining features.
- `.uns["experiment"]`: the experiment's details, keyed by the names in `EXPERIMENT_KEYS`, each as
  text. Empty text when not set in `experiment.json`.
- `.uns["condition_columns"]`: the condition columns (`Experiment.condition_columns`).
- `.uns["derived_features"]`: a DataFrame with the `name` and `formula` of each derived feature, as
  text.
- `.uns["plate"]`: the metadata table of every well in `well_list`
  (`fouri.metadata.config_to_table`), every column except `sample_ID` as text.
- `.uns["microscope"]`: a dict with the value of each column in `MICROSCOPE_COLUMNS` in the round
  tables. None for a value that differs between rows of the round tables or is not recorded.
- `.uns["round_tables"]`: the round tables of the wells in the cell table, concatenated.
- `.uns["cell_table"]`: a dict with the key `id`, the cell table id. The id is a new uuid4 hex
  string for each build.

Batch effects (`fouri.batch`) adds the layer `COMBAT_LAYER` and `.uns["batch_effects"]` to the file.
A file written by `build_adata` has neither.
"""

import uuid
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import anndata as ad
import pandas as pd

from fouri.config import Experiment
from fouri.features import MEASURES, metadata_obs_columns, standardize_columns
from fouri.io import COMBAT_LAYER, adata_path, adata_sub_path, fullest_df_path, read_round_table, written_whole
from fouri.metadata import config_to_table, feature_prefix
from fouri.report import say

POSITION_COLUMNS = ["centroid-0", "centroid-1", "bbox-0", "bbox-1", "bbox-2", "bbox-3", "orientation"]
OLD_COLS_TO_DROP = ["nuc_mask", "ring_mask"]

CHANNEL_COLUMNS = ["round_index", "channel_name", "excitation_nm", "emission_nm", "exposure_ms"]
MICROSCOPE_COLUMNS = ["pixel_size_um", "objective", "bit_depth"]
EXPERIMENT_KEYS = ["experiment_key", "experiment_name", "cell_type", "passage", "date_completed", "notes"]


def is_current_subsample(table_uns: Mapping[str, Any], subsample_uns: Mapping[str, Any]) -> bool:
    """Return whether a subsample was drawn from the current cell table.

    Compares the cell table id in `table_uns["cell_table"]["id"]` with the id in
    `subsample_uns["subsample"]["cell_table"]`, copied when the subsample was drawn
    (`fouri.embedding.draw_subsample`).

    Parameters
    ----------
    table_uns : Mapping[str, Any]
        The `.uns` of the `standard_adata.h5ad` file.
    subsample_uns : Mapping[str, Any]
        The `.uns` of the `standard_adata_sub.h5ad` file.

    Returns
    -------
    bool
        True if both ids are present and equal. False if either id is missing.
    """
    table_id = table_uns.get("cell_table", {}).get("id")
    subsample_id = subsample_uns.get("subsample", {}).get("cell_table")

    return table_id is not None and subsample_id is not None and table_id == subsample_id


def check_subsample(table_uns: Mapping[str, Any], subsample_uns: Mapping[str, Any]) -> None:
    """Require the cell table and a subsample to have the same cell table id.

    The ids compared are those of `is_current_subsample`.

    Parameters
    ----------
    table_uns : Mapping[str, Any]
        The `.uns` of the `standard_adata.h5ad` file.
    subsample_uns : Mapping[str, Any]
        The `.uns` of the `standard_adata_sub.h5ad` file.

    Raises
    ------
    ValueError
        If `table_uns` does not have a cell table id (the message says to build the cell table
        again), or the subsample's id is missing or differs from the cell table id (the message says
        to run Embedding again with overwrite).
    """
    table_id = table_uns.get("cell_table", {}).get("id")
    if table_id is None:
        raise ValueError("The adata cell table was built by an older version. Build the cell table again.")
    if not is_current_subsample(table_uns, subsample_uns):
        raise ValueError(
            "The subsampled table was made from an outdated cell table. Rerun embedding with overwrite on."
        )


def build_adata(exp: Experiment, fullest_df: pd.DataFrame, labels: Sequence[str] = ()) -> ad.AnnData:
    """Build the AnnData and write the cell table files `fullest_df.csv` and `standard_adata.h5ad`.

    The columns in `OLD_COLS_TO_DROP`, found in older cell data files, are dropped from `fullest_df`
    when present. The features are the number columns of `fullest_df` that are not `.obs` columns.
    Columns that are neither `.obs` columns nor number columns are left out of the AnnData. Each
    feature is z-scored for every cell, with the mean and the sample SD of the included cells. Every
    cell counts as included when `fullest_df` does not have an `included` column. A feature is left
    out of `.X` when an included cell has a missing or infinite value, or when every included cell
    has the same value. The features left out are reported by name. An excluded cell may have a
    missing or infinite z-score.

    `.var`, `.uns["microscope"]`, and `.uns["round_tables"]` are read from the round tables of the
    wells in `fullest_df`. Each value left empty for differing between round tables is reported.
    `read_round_table` raises `FileNotFoundError` if the round table of a well does not exist,
    before any file is written. The layout of the AnnData is in the module's `Notes`.

    Writes `fullest_df`, without the index, to the `fullest_df.csv` file (`fullest_df_path`) and the
    AnnData to the `standard_adata.h5ad` file (`adata_path`). Each file is first written to a
    temporary file (ending in `.partial`). The temporary files are renamed over the two files only
    after both writes succeed. A failed write or rename leaves both files as they were. The
    temporary files are removed. A failed rename raises `OSError` naming the file not replaced.

    When the `standard_adata_sub.h5ad` file has the layer `COMBAT_LAYER`, the layer is removed and
    the file is written again atomically (`written_whole`). The rest of the file is unchanged.
    Reports the number of cells and features saved.

    Parameters
    ----------
    exp : Experiment
        The Experiment that holds the files.
    fullest_df : pd.DataFrame
        The cell table, with one row per cell, as built by `fouri.run.build_cell_table`. Must have a
        `well` column. An `included` column, when present, must be boolean.
    labels : Sequence[str], default=()
        The names of the label columns of `fullest_df` (`fouri.labels`), included in `.obs`. A name
        without a column in `fullest_df` is ignored.

    Returns
    -------
    ad.AnnData
        The AnnData written to the `standard_adata.h5ad` file.

    Notes
    -----
    `fullest_df` is not modified.
    """
    fullest_df = fullest_df.drop(columns=OLD_COLS_TO_DROP, errors="ignore")
    names = [f"C_{i}" for i in range(len(fullest_df))]

    obs_columns = ["label", "well", "included", *labels, *metadata_obs_columns(exp), *POSITION_COLUMNS]
    obs = fullest_df[[col for col in obs_columns if col in fullest_df.columns]].copy()
    obs.index = pd.Index(names)

    included = (
        fullest_df["included"] if "included" in fullest_df.columns else pd.Series(data=True, index=fullest_df.index)
    )
    numbered = fullest_df.drop(columns=obs.columns).select_dtypes("number")
    features = standardize_columns(numbered, included)
    features_included = features[included]
    numbered_included = numbered[included]
    unusable = [
        col for col in features.columns if features_included[col].isna().any() or numbered_included[col].nunique() <= 1
    ]
    if unusable:
        say(
            "Left out of the AnnData because some cells have unusable values or all cells have the same value:"
            + "".join(f"\n{column}" for column in unusable)
            + "\n"
        )
        features = features.drop(columns=unusable)
    features.index = pd.Index(names)

    round_tables = pd.concat([read_round_table(exp, well) for well in fullest_df["well"].unique()], ignore_index=True)
    adata = ad.AnnData(
        X=features.to_numpy(),
        obs=obs,
        var=_feature_table(exp, features.columns, round_tables),
        uns=_experiment_info(exp, round_tables),
    )

    adata.uns["cell_table"] = {"id": uuid.uuid4().hex}

    df_path = fullest_df_path(exp)
    ad_path = adata_path(exp)
    partial_df = df_path.with_name(f"{df_path.name}.partial")
    partial_adata = ad_path.with_name(f"{ad_path.name}.partial")
    try:
        fullest_df.to_csv(partial_df, index=False)
        adata.write_h5ad(partial_adata)
    except BaseException:
        partial_df.unlink(missing_ok=True)
        partial_adata.unlink(missing_ok=True)
        raise
    _replace_together(partial_df, df_path, partial_adata, ad_path)

    adata_sub = adata_sub_path(exp)
    if adata_sub.exists():
        sub = ad.read_h5ad(adata_sub)
        if COMBAT_LAYER in sub.layers:
            del sub.layers[COMBAT_LAYER]
            with written_whole(adata_sub) as partial:
                sub.write_h5ad(partial)
    say(f"Saved {adata.n_obs:,} cells and {adata.n_vars} features to {adata_path(exp)}")
    return adata


def _not_replaced(path: Path, error: OSError) -> OSError:
    return OSError(
        f"Could not replace {path.name}: {error}. Close any program that has it open and run Build cell table "
        "again; both files are as they were."
    )


def _replace_together(partial_df: Path, df_path: Path, partial_adata: Path, ad_path: Path) -> None:
    previous_df = df_path.with_name(f"{df_path.name}.previous")
    had_df = df_path.exists()
    try:
        if had_df:
            Path.replace(df_path, previous_df)
        try:
            Path.replace(partial_df, df_path)
        except OSError:
            if had_df:
                Path.replace(previous_df, df_path)
            raise
    except OSError as error:
        partial_df.unlink(missing_ok=True)
        partial_adata.unlink(missing_ok=True)
        raise _not_replaced(df_path, error) from error

    try:
        Path.replace(partial_adata, ad_path)
    except OSError as error:
        if had_df:
            Path.replace(previous_df, df_path)
        else:
            df_path.unlink()
        partial_adata.unlink(missing_ok=True)
        raise _not_replaced(ad_path, error) from error
    previous_df.unlink(missing_ok=True)


def _feature_table(exp: Experiment, features: Iterable[str], round_tables: pd.DataFrame) -> pd.DataFrame:
    """Describe each feature: its kind, and for channel features round, signal and acquisition."""
    channels = _same_in_every_well(round_tables, ["round_name", "signal"], CHANNEL_COLUMNS)
    rows = [
        {
            "feature": f"{feature_prefix(str(channel.round_name), str(channel.signal))}_{measure}",
            "kind": "channel",
            "round": channel.round_name,
            "signal": channel.signal,
            "measure": measure,
            **{col: getattr(channel, col) for col in CHANNEL_COLUMNS},
        }
        for channel in channels.itertuples()
        for measure in MEASURES
    ]
    table = pd.DataFrame(rows).set_index("feature").reindex(pd.Index(features))
    derived = {spec["name"] for spec in exp.derived_features}
    table["kind"] = [
        kind if isinstance(kind, str) else ("derived" if name in derived else "shape")
        for name, kind in zip(table.index, table["kind"], strict=True)
    ]
    # text as pandas strings: missing values stay missing, which anndata can save
    text = ["kind", "round", "signal", "measure", "channel_name"]
    return table.astype(dict.fromkeys(text, str) | dict.fromkeys(CHANNEL_COLUMNS[2:], float) | {"round_index": float})


def _experiment_info(exp: Experiment, round_tables: pd.DataFrame) -> dict[str, Any]:
    """Describe the experiment: setup-form details, formulas, plate, microscope, round tables."""
    microscope = _same_in_every_well(round_tables.assign(all="all"), ["all"], MICROSCOPE_COLUMNS)
    plate = config_to_table(exp.well_list, exp.well_metadata)
    text = [col for col in plate.columns if col != "sample_ID"]
    derived = exp.derived_features
    return {
        "experiment": {key: str(exp.config.get(key) or "") for key in EXPERIMENT_KEYS},
        "condition_columns": list(exp.condition_columns),
        "derived_features": pd.DataFrame(
            {"name": [spec["name"] for spec in derived], "formula": [spec["formula"] for spec in derived]},
            dtype=str,
        ),
        "plate": plate.astype(dict.fromkeys(text, str)),
        "microscope": {
            col: (None if pd.isna(value) else value.item() if hasattr(value, "item") else value)
            for col, value in microscope.iloc[0].items()
            if col != "all"
        },
        "round_tables": round_tables.astype(dict.fromkeys(round_tables.select_dtypes(["object", "str"]).columns, str)),
    }


def _same_in_every_well(round_tables: pd.DataFrame, keys: list[str], columns: list[str]) -> pd.DataFrame:
    """One row per group of `keys`; a column that differs between wells is left empty and named."""
    rows = []
    for key, group in round_tables.groupby(keys, sort=False):
        row = dict(zip(keys, key if isinstance(key, tuple) else (key,), strict=True))
        for col in columns:
            values = group[col].dropna().unique()
            if len(values) > 1:
                say(f"{' '.join(map(str, row.values()))}: {col} differs between wells, left empty")
            row[col] = values[0] if len(values) == 1 else None
        rows.append(row)
    return pd.DataFrame(rows)
