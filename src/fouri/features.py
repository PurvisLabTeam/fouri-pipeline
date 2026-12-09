"""Cell table assembly, derived features, z-scores, and feature cut-offs.

`build_fullest_df` joins the cell data files of the given wells with each well's metadata into the
cell table. `add_derived_features` adds the derived features to the cell table. `measured_columns`,
`metadata_obs_columns`, and `reserved_names` list column names of the cell table.
`standardize_columns` computes z-scores. `suggest_cutoffs` computes the suggested cut-offs for a
feature. `middle_values` selects the values used for the suggested cut-offs. `curve_range` computes
the range of the values' density. `threshold_labels` assigns values to classes by cut-offs.
`stratified_rows` draws a random subsample of cells stratified by well.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats
from scipy.signal import find_peaks
from scipy.stats import gaussian_kde, zscore
from skimage.filters import threshold_multiotsu, threshold_otsu

from fouri.config import Experiment
from fouri.io import cell_data_path, read_round_table
from fouri.metadata import feature_prefix, plate_sort_key
from fouri.report import say

DEFAULT_SDS: Final[float] = 3.0
DEFAULT_CELLS_PER_WELL: Final[int] = 2000
MEASURES: Final[list[str]] = ["nuc_mean", "ring_mean", "total_nuc_protein", "nuc_cyto_ratio"]
STRATA_SEED: Final[int] = 0

_CHANNEL_SUFFIXES = [*MEASURES, "covered"]

_SHAPE_IDENTITY: Final[list[str]] = [
    "label",
    "nuc_area",
    "orientation",
    "axis_major_length",
    "axis_minor_length",
    "ring_area",
    *[f"bbox-{i}" for i in range(4)],
    *[f"centroid-{i}" for i in range(2)],
]

_OBS_NAMES = {"treatment_time": "treatment time"}

_NO_LABEL = np.array(None)

_OTSU_BINS = 1024


@dataclass(frozen=True)
class Strata:
    """A random subsample of cells stratified by well, drawn by `stratified_rows`.

    Attributes
    ----------
    rows : pd.Index
        The row labels of the cells that were drawn, in the order of the index that was passed to
        `stratified_rows`.
    per_well : int
        The number of cells drawn from each well. 0 when no cell is shown.
    excluded : list[str]
        The wells that do not have any shown cells, sorted by plate row, then by column.
    """

    rows: pd.Index
    per_well: int
    excluded: list[str]


class Threshold(StrEnum):
    """Methods of cut-off suggestion used by `suggest_cutoffs`.

    Each member's value is the method's name in the histogram legend
    (`fouri.plots.plot_threshold_histogram`).

    Attributes
    ----------
    OTSU : , default="Otsu"
        Otsu's method. A single cut-off.
    OTSU_2CUT : , default="Otsu, 2 cut"
        Multi-Otsu thresholding into three classes. Two cut-offs.
    VALLEY : , default="Valley"
        The lowest point of the kernel density estimate between the estimate's two tallest peaks. A
        single cut-off.
    """

    OTSU = "Otsu"
    OTSU_2CUT = "Otsu, 2 cut"
    VALLEY = "Valley"


def stratified_rows(wells: pd.Series, shown: pd.Series, cap: int, *, seed: int = STRATA_SEED) -> Strata:
    """Draw a random subsample of the cells shown on the page by well.

    Parameters
    ----------
    wells : pd.Series
        The well of each cell (e.g., `B02`), indexed by the cell's row.
    shown : pd.Series
        Whether each cell is shown on the page, aligned on the index of `wells`. On the Labels page,
        a shown cell is kept by the saved filters and has a value to plot.
    cap : int
        The maximum number of cells to draw from each well. Must be at least 1. Every well gives the
        same number of cells: `cap`, or the minimum number of shown cells for a well. For example,
        a `cap` of 2,000 and wells with 5,000, 3,000, and 800 shown cells give 800 cells per well.
        A well with no shown cell is excluded.
    seed : int, default=STRATA_SEED
        The random seed of the draw. One generator draws the wells in plate order.

    Returns
    -------
    Strata
        The `Strata` object with the rows drawn, the number drawn from each well, and the wells that
        were excluded.

    Raises
    ------
    ValueError
        If `cap` is less than 1.
    """
    if cap < 1:
        raise ValueError(f"Subsample cap parameter must be >= 1. Got {cap}.")
    well_counts = shown.groupby(wells).sum()
    drawn_wells = sorted(well_counts[well_counts > 0].index, key=plate_sort_key)
    excluded = sorted(well_counts[well_counts == 0].index, key=plate_sort_key)
    if drawn_wells == []:
        return Strata(rows=pd.Index([]), per_well=0, excluded=excluded)

    drawn = pd.Series(False, index=wells.index, dtype=bool)
    per_well = min(cap, int(well_counts[well_counts > 0].min()))
    rng = np.random.default_rng(seed)
    for well in drawn_wells:
        cells = wells.index[(wells == well) & shown]
        draw = rng.choice(cells, size=per_well, replace=False)
        drawn.loc[draw] = True

    return Strata(rows=wells[drawn].index, per_well=per_well, excluded=excluded)


def cell_data_columns(exp: Experiment, well: str) -> list[str]:
    """List the column names of the cell data file Measure cells writes for a well.

    Computes the names from the well's round table (`read_round_table`):

    - `label`, `nuc_area`, `ring_area`, and the shape columns (`fouri.measure`).
    - `<prefix>_<measure>` for each channel of each round and each measure of `MEASURES`, `<prefix>`
      built by `feature_prefix` from the round name and the signal (e.g., `R0_pRB_nuc_mean`).
    - `<prefix>_covered` for each channel of each round.
    - `well`.

    Parameters
    ----------
    exp : Experiment
        The Experiment that holds the round table.
    well : str
        The well, zero-padded (e.g., `B02`).

    Returns
    -------
    list[str]
        The column names, sorted lexicographically, without repeats.
    """
    table = read_round_table(exp, well)
    cols = [
        f"{feature_prefix(round_name, signal)}_{suffix}"
        for round_name, signal in zip(table["round_name"], table["signal"], strict=True)
        for suffix in _CHANNEL_SUFFIXES
    ]
    cols.extend(_SHAPE_IDENTITY)
    cols.append("well")

    return sorted(dict.fromkeys(cols))


def measured_columns(exp: Experiment) -> list[str]:
    """List the column names of the cell data files, except `well`, from the wells' round tables.

    Combines the column names `cell_data_columns` gives for each well in `well_list` that has a
    round table file, whether or not the well was measured. A well without a round table file is
    skipped.

    Parameters
    ----------
    exp : Experiment
        The Experiment that holds the round tables.

    Returns
    -------
    list[str]
        The column names, sorted lexicographically, without repeats. Empty if no well in `well_list`
        has a round table file.
    """
    measured = []
    for well in exp.well_list:
        try:
            measured.extend(cell_data_columns(exp, well))
        except FileNotFoundError:
            # does not have a round table file
            continue

    if measured == []:
        # No well was converted yet.
        return measured

    measured = sorted(dict.fromkeys(measured))
    measured.remove("well")
    return measured


def reserved_names(exp: Experiment) -> set[str]:
    """Return the reserved column names of the cell table.

    Parameters
    ----------
    exp : Experiment
        The Experiment that holds the round tables and the well metadata.

    Returns
    -------
    set[str]
        The names of the measured columns (`measured_columns`), the metadata columns
        (`metadata_obs_columns`), `sample_ID`, `well`, `label`, and `included`.
    """
    return {*measured_columns(exp), *metadata_obs_columns(exp), "sample_ID", "well", "label", "included"}


def unrecognized_cell_data(exp: Experiment, wells: Sequence[str]) -> list[str]:
    """List the wells whose cell data file does not have columns recognized by this pipeline.

    Parameters
    ----------
    exp : Experiment
        The Experiment that holds the cell data files and round tables.
    wells : Sequence[str]
        The wells to check, zero-padded (e.g., `B02`). Each well must have a cell data file and a
        round table file.

    Returns
    -------
    list[str]
        The wells with unrecognized or missing columns.

    Notes
    -----
    The order of columns is not compared.
    """
    unrecognized_wells = []
    for well in wells:
        data = pd.read_csv(cell_data_path(exp, well), nrows=0)
        expected_cols = set(cell_data_columns(exp, well))
        found_cols = set(data.columns)
        if expected_cols != found_cols:
            unrecognized_wells.append(well)

    return unrecognized_wells


def build_fullest_df(exp: Experiment, wells: Sequence[str]) -> pd.DataFrame:
    """Join the cell data files of the given wells into a cell table, with each well's metadata.

    Reads the cell data file of each well (`cell_data_path`) in the order of `wells`. Adds one
    column per key of the well's metadata in `Experiment.well_metadata`, with `treatment_time`
    renamed to `treatment time`. Reports the number of cells in each well, then the total. A
    metadata column (`metadata_obs_columns`) that no given well has is added with empty values. A
    cell whose well does not have a value for a metadata column has an empty value. Every metadata
    column other than `sample_ID` is converted to text. `sample_ID` becomes a categorical column of
    the values in `Experiment.well_metadata`.

    A missing cell data file raises `FileNotFoundError` from `pandas.read_csv`. An empty `wells`
    raises `ValueError` from `pandas.concat`. When no well in `well_list` has a `sample_ID`,
    `KeyError` is raised.

    Parameters
    ----------
    exp : Experiment
        The Experiment that holds the cell data files and the well metadata.
    wells : Sequence[str]
        The wells to join, zero-padded (e.g., `B02`). Must be in `well_list`.

    Returns
    -------
    pd.DataFrame
        The cell table, one row per cell, with the cell data columns, then the metadata columns.
    """
    frames = []
    metadata = exp.well_metadata
    for well in wells:
        meta = metadata[well]
        df = pd.read_csv(cell_data_path(exp, well), sep=",")
        meta_df = pd.DataFrame(
            {_OBS_NAMES.get(c, c): [v] * len(df) for c, v in meta.items()},
            index=df.index,
        )
        frames.append(pd.concat([df, meta_df], axis=1))
        say(f"Well {well}: {len(frames[-1]):,} cells")
    fullest_df = pd.concat(frames, ignore_index=True)
    say(f"{len(fullest_df):,} cells in {len(frames)} wells")
    for column in metadata_obs_columns(exp):
        if column not in fullest_df.columns:
            fullest_df[column] = np.nan
    fullest_df = fullest_df.astype({col: str for col in metadata_obs_columns(exp) if col != "sample_ID"})
    fullest_df["sample_ID"] = fullest_df["sample_ID"].astype("category")
    return fullest_df


def threshold_labels(values: pd.Series, cutoffs: Sequence[float], classes: Sequence[str]) -> pd.Categorical:
    """Assign each value to a class by one or two cut-offs.

    The cut-offs are sorted in ascending order. Each value is assigned as follows:

    - One cut-off: the first class below the cut-off, the second class at or above the cut-off.
    - Two cut-offs: the first class below the lower cut-off, the second class from the lower to the
      upper cut-off inclusive, the third class above the upper cut-off.

    A NaN or infinite value means no class.

    Parameters
    ----------
    values : pd.Series
        The feature's value for each cell.
    cutoffs : Sequence[float]
        The cut-offs, in the feature's units, in either order. Must have 1 or 2 values.
    classes : Sequence[str]
        The class names, in order from the lowest values to the highest. Must have one more name
        than `cutoffs`.

    Returns
    -------
    pd.Categorical
        The class of each value, in the order of `values`. The categories are `classes` in the given
        order. A value in no class is missing.

    Raises
    ------
    ValueError
        If `cutoffs` does not have 1 or 2 values.
    """
    cutoffs = sorted(cutoffs)
    classes = list(classes)
    n_cutoffs = len(cutoffs)
    finite = np.isfinite(values)
    if n_cutoffs == 1:
        cutoff = cutoffs[0]
        return pd.Categorical(
            np.select([finite & (values < cutoff), finite & (values >= cutoff)], classes, default=_NO_LABEL),
            categories=classes,
        )
    if n_cutoffs == 2:
        cut_lo = cutoffs[0]
        cut_hi = cutoffs[1]
        return pd.Categorical(
            np.select(
                [
                    finite & (values < cut_lo),
                    finite & ((values >= cut_lo) & (values <= cut_hi)),
                    finite & (values > cut_hi),
                ],
                classes,
                default=_NO_LABEL,
            ),
            categories=classes,
        )
    raise ValueError(f"Invalid number of cutoffs: {n_cutoffs}. Use 1 or 2 values only.")


def middle_values(values: npt.NDArray[np.float64], sds: float = DEFAULT_SDS) -> npt.NDArray[np.float64]:
    """Return the values within `sds` standard deviations of the mean.

    The mean and the population standard deviation are computed over the non-NaN values. A value at
    exactly `sds` standard deviations from the mean is kept. NaN values are excluded.

    Parameters
    ----------
    values : npt.NDArray[np.float64]
        The feature's value for each cell.
    sds : float, default=DEFAULT_SDS
        The number of standard deviations from the mean within which a value is kept.

    Returns
    -------
    npt.NDArray[np.float64]
        The values kept, in the order of `values`. Empty if the standard deviation is 0 or `values`
        contains an infinite value.
    """
    z_scores = zscore(values, nan_policy="omit")
    mask = np.abs(z_scores) <= sds
    return values[mask]


def _smoothed_curve(values: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    smoothed = gaussian_kde(values)
    positions = np.linspace(start=np.min(values), stop=np.max(values), num=2000)
    heights = smoothed(positions)
    return positions, heights


def curve_range(values: npt.NDArray[np.float64], sds: float = DEFAULT_SDS) -> tuple[float, float]:
    """Return the range over which the density of the middle values is at least 1% of the maximum.

    The density is a Gaussian kernel density estimate of `middle_values(values, sds)`, evaluated at
    2000 evenly spaced points from the lowest to the highest middle value.
    `scipy.stats.gaussian_kde` raises `ValueError` when fewer than two middle values are left.

    Parameters
    ----------
    values : npt.NDArray[np.float64]
        The feature's value for each cell.
    sds : float, default=DEFAULT_SDS
        The number of standard deviations from the mean within which a value is used.

    Returns
    -------
    low : float
        The lowest evaluation point at which the density is at least 1% of the maximum.
    high : float
        The highest evaluation point at which the density is at least 1% of the maximum.
    """
    trimmed = middle_values(values, sds)
    positions, heights = _smoothed_curve(trimmed)
    tallest = np.max(heights)
    positions = positions[heights >= 0.01 * tallest]
    return float(positions[0]), float(positions[-1])


def suggest_cutoffs(values: npt.NDArray[np.float64], sds: float = DEFAULT_SDS) -> dict[Threshold, list[float]]:
    """Compute the cut-offs suggested by each `Threshold` method for a feature's values.

    The cut-offs are computed from `middle_values(values, sds)`:

    - `Threshold.OTSU`: Otsu's threshold over a histogram of `_OTSU_BINS` bins.
    - `Threshold.OTSU_2CUT`: the two multi-Otsu thresholds for three classes over a histogram of
      `_OTSU_BINS` bins.
    - `Threshold.VALLEY`: the point of lowest density between the two tallest peaks of the density.
      The density is a Gaussian kernel density estimate, evaluated at 2000 evenly spaced points from
      the lowest to the highest middle value. Left out when the density has fewer than two peaks
      (`scipy.signal.find_peaks`).

    `skimage.filters.threshold_otsu` raises `IndexError` when no middle value is left.
    `skimage.filters.threshold_multiotsu` raises `ValueError` when the middle values fall in fewer
    than three distinct histogram bins.

    Parameters
    ----------
    values : npt.NDArray[np.float64]
        The feature's value for each cell.
    sds : float, default=DEFAULT_SDS
        The number of standard deviations from the mean within which a value is used.

    Returns
    -------
    dict[Threshold, list[float]]
        The cut-offs of each method, keyed by method, each list in ascending order.
    """
    values = middle_values(values, sds)

    cutoffs = {}
    cutoffs[Threshold.OTSU] = [float(threshold_otsu(values, nbins=_OTSU_BINS))]  # type: ignore[no-untyped-call]
    cutoffs[Threshold.OTSU_2CUT] = [float(val) for val in threshold_multiotsu(values, classes=3, nbins=_OTSU_BINS)]  # type: ignore[no-untyped-call]

    positions, heights = _smoothed_curve(values)
    peak_positions, _ = find_peaks(heights)
    peaks = sorted((int(peak) for peak in peak_positions), reverse=True, key=lambda peak: heights[peak])
    if len(peaks) > 1:
        left, right = sorted(peaks[:2])  # the two tallest, left to right
        cutoff_position = left + np.argmin(heights[left : right + 1])
        cutoffs[Threshold.VALLEY] = [float(positions[cutoff_position])]

    return cutoffs


def metadata_obs_columns(exp: Experiment) -> list[str]:
    """Return the cell table's metadata columns, `treatment_time` renamed to `treatment time`."""
    return [_OBS_NAMES.get(c, c) for c in exp.metadata_columns]


def add_derived_features(df: pd.DataFrame, derived_features: Sequence[Mapping[str, str]]) -> pd.DataFrame:
    """Add a column for each derived feature, computed from the feature's formula.

    The derived features are added in order. A formula may use the columns of the earlier derived
    features. Reports each derived feature added. A derived feature whose formula uses a column that
    `df` does not have is reported and skipped. Other errors in a formula are raised by
    `pandas.DataFrame.eval` (e.g., `SyntaxError`). A derived feature named as an existing column
    replaces that column.

    Parameters
    ----------
    df : pd.DataFrame
        The cell table.
    derived_features : Sequence[Mapping[str, str]]
        The derived features, as held in `Experiment.derived_features`. Each `formula` is an
        expression in the syntax of `pandas.DataFrame.eval`, over the column names of `df`.

    Returns
    -------
    pd.DataFrame
        A copy of `df` with a column for each derived feature not skipped.

    Notes
    -----
    `df` is not modified.
    """
    df = df.copy()  # one contiguous block, so adding columns one by one stays fast
    for spec in derived_features:
        name, formula = spec["name"], spec["formula"]
        try:
            df[name] = df.eval(formula)
            say(f"added {name} = {formula}")
        except (pd.errors.UndefinedVariableError, KeyError) as e:
            say(f"SKIPPED {name} = {formula}  ({e})")
    return df


def standardize_columns(df: pd.DataFrame, include: pd.Series[bool] | None = None) -> pd.DataFrame:
    """Compute the z-score of each value from the mean and SD of the column's included rows.

    The mean and the sample standard deviation (`ddof=1`) of each column are computed over the rows
    where `include` is True. The z-scores are computed for every row. A column with a NaN value in
    an included row, or with a standard deviation of 0, is NaN in every row. The `RuntimeWarning`
    for precision loss is suppressed.

    Parameters
    ----------
    df : pd.DataFrame
        The table to standardize. Every column must be numeric.
    include : pd.Series[bool] | None, default=None
        Whether each row is used for the mean and standard deviation, aligned on the index of `df`.
        None uses every row.

    Returns
    -------
    pd.DataFrame
        The z-scores, with the columns and index of `df`.
    """
    include = include if include is not None else pd.Series(True, index=df.index)
    selected = df[include]
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning, message="Precision loss")
        standardized = stats.zmap(df, selected, ddof=1)
    return pd.DataFrame(data=standardized, columns=df.columns, index=df.index)
