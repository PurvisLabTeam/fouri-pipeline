"""Batch effect metrics and ComBat batch correction for the Batch effects step.

`correct_batches` is the Batch effects step. `batch_labels` and `condition_labels` return the batch
and the condition of each cell. `conditions_in_batches`, `used_conditions`, `condition_shares`,
`uneven_conditions`, and `batch_groups` describe the spread of the conditions over the batches.
`batch_metrics` computes the batch effect metrics. `why_not_combat` returns the message refusing
batch correction. `combat` corrects values with ComBat. `log_columns` lists the features
log-transformed before ComBat. `default_keep` lists the condition columns kept by default.

Notes
-----
A "condition" is an experimental condition: a group of cells sharing the value of each independent
variable in the experiment (e.g., drug, dose, treatment time). Differences between conditions are
biological variation. Differences between batches (e.g., replicates) of the same condition are the
batch effect. This includes technical variation, such as differences in staining or imaging between
wells. The batch effect metrics measure the differences between batches within each condition.
ComBat adjusts the mean and variance of each feature in each batch, with the conditions as
covariates, and keeps the differences between conditions (`combat`).

The kept columns are `.obs` columns that identify the condition, given as `keep`. These columns are
the biology to "keep" (avoid correcting out) on the Batch effects page (defaults to the condition
columns, `default_keep`). The condition of a cell is the cell's values in the kept columns, joined
by a separator (`CONDITION_JOIN`) in the order of kept columns (e.g., `DMSO · 24` for the kept
columns `treatment` and `treatment time`). A missing value, empty text, or whitespace-only text is
considered a blank value. A cell with a blank value in a kept column does not have a condition.
Without any kept columns, every cell has the condition `NO_CONDITION`.

A condition is used when the condition has cells in two or more batches. The used cells are the
cells of a used condition that have a batch. Two batches are linked when a used condition has cells
in both. Natural order sorts numbers by value and text regardless of case (e.g., `B9` < `B10`).

`correct_batches` adds the layer `fouri.io.COMBAT_LAYER` and `.uns["batch_effects"]` to the
`standard_adata.h5ad` file (`fouri.adata`). The layer holds the ComBat-corrected value of each `.X`
feature for each cell, as float64, z-scored with the means and SDs used for `.X`. The layer is NaN
for every cell other than the included used cells. When the `standard_adata_sub.h5ad` file was drawn
from the current cell table, `correct_batches` also writes the layer to that file, each row matched
by `well` and `label`. Build cell table writes the `standard_adata.h5ad` file without either and
removes the layer from the `standard_adata_sub.h5ad` file (`fouri.adata.build_adata`).

`.uns["batch_effects"]` has the keys:

- `batch`: the batch column (e.g., `well`).
- `keep`: the kept columns, in the order given.
- `log_transformed`: the features log-transformed with `numpy.log1p` before ComBat, in `log_columns`
  order. Empty when the `log_intensities` parameter of `correct_batches` is False, or when `.var`
  has no channel feature with a measure in `LOG_MEASURES`.
- `conditions`: the used conditions, in natural order.
- `left_out`: the conditions that only have a single batch, in descending order of cell count.
- `blank_wells`: a dict of the wells with cells left out due to a blank value in the batch column
  or in a kept column. The dict is keyed by well, in plate order (row then column). Each value is
  the number of the well's included cells that were left out of the correction (e.g.,
  `{"E02": 1840, "E09": 1532}`).
- `groups`: the groups of linked batches (`batch_groups`) as a dict of lists with keys:
    - `batches`: the batches of every group, in group order.
    - `values`: the 0-based group number of each batch in `batches`.
    - e.g., `{"batches": ["B02", "C02", "B09", "E02"], "values": [0, 0, 1, 1]}`
- `shares`: the share of each batch's used cells in each used condition (`condition_shares`) as a
  dict with keys:
    - `batches`: the batch of each row of `values`.
    - `conditions`: the used condition of each column of `values`.
    - `values`: the shares, shaped as (batches, conditions).
    - e.g., for the batch `plate row`, `{"batches": ["B", "C"], "conditions": ["DMSO", "nutlin"],
      "values": [[0.5, 0.5], [0.6, 0.4]]}`
- `adjustment`: the mean of each batch's used cells' corrected z-score minus the `.X` z-score of
  each feature, as a dict with keys:
    - `batches`: the batch of each row of `values`, in natural order.
    - `features`: the feature of each column of `values`.
    - `values`: the mean adjustments, shaped (batches, features).
    - e.g., `{"batches": ["B02", "C02"], "features": ["R1_pRB_nuc_mean"],
      "values": [[0.12], [-0.11]]}`
- `uneven`: the conditions spread unevenly within each group of linked batches
  (`uneven_conditions`), one row per condition. The row contains the condition, the batch with the
  lowest share, and the batch with the highest share.
- `before`, `after`, and `reference`: the batch effect metrics (`BatchMetrics`) on `.X`, on the
  corrected z-scores, and on the reference correction (`correct_batches`).

Each of `before`, `after`, and `reference` is a dict with the keys:

- `batch_median`, `features_over`, `chance`, `top`, `classifier`, and `condition_median`: the
  `BatchMetrics` fields of the same name. `classifier` and `condition_median` are absent when None.
- `classifier_by_condition` and `chance_by_condition`: the `BatchMetrics` fields with the same
  names, as dicts with the keys:
    - `conditions`: the condition of each entry of `values`.
    - `values`: the balanced accuracy, or the chance, of each condition.
    - e.g., `{"conditions": ["DMSO", "nutlin"], "values": [0.58, 0.61]}`
- `features` and `shares`: the features and the share of variance explained by batch for each
  feature (`BatchMetrics.shares`).

anndata reads each list back as an array.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final, cast

import anndata as ad
import numpy as np
import numpy.typing as npt
import pandas as pd

from fouri import io
from fouri.adata import check_subsample, is_current_subsample
from fouri.config import Experiment
from fouri.features import metadata_obs_columns
from fouri.io import adata_sub_path, fullest_df_path
from fouri.metadata import natural_key, normalize_well, plate_sort_key
from fouri.report import say

PLATE_ROW: Final[str] = "plate row"
PLATE_COLUMN: Final[str] = "plate column"
NO_CONDITION: Final[str] = "all cells"
CONDITION_JOIN: Final[str] = " · "
SHARE_OVER: Final[float] = 0.10
TOP_FEATURES: Final[int] = 15
CLASSIFIER_CELLS: Final[int] = 5_000
CLASSIFIER_TREES: Final[int] = 100
CLASSIFIER_FOLDS: Final[int] = 3
NEAR_CHANCE: Final[float] = 0.05

LOG_MEASURES: Final[tuple[str, ...]] = ("nuc_mean", "ring_mean", "total_nuc_protein")


@dataclass(frozen=True)
class BatchMetrics:
    """Batch effect metrics computed on the used cells by `batch_metrics`.

    Attributes
    ----------
    shares : pd.Series
        The share of variance explained by batch for each feature, indexed by feature name.
    batch_median : float
        The median of `shares` over the features.
    features_over : int
        The number of features with a share above `SHARE_OVER`.
    classifier : float | None
        The balanced accuracy of a random forest predicting the batch of each cell. None when no
        condition is scored.
    chance : float
        The balanced accuracy expected by chance.
    classifier_by_condition : pd.Series
        The balanced accuracy of the random forest for each scored condition, indexed by condition.
    chance_by_condition : pd.Series
        The balanced accuracy expected by chance for each scored condition, indexed by condition.
    condition_median : float | None
        The median over the features of the share of variance explained by condition. None with a
        single used condition.
    top : list[str]
        The `TOP_FEATURES` features with the largest shares, in descending order of share.
    """

    shares: pd.Series
    batch_median: float
    features_over: int
    classifier: float | None
    chance: float
    classifier_by_condition: pd.Series
    chance_by_condition: pd.Series
    condition_median: float | None
    top: list[str]


def log_columns(var: pd.DataFrame) -> list[str]:
    """List the channel features of `var` with a measure in `LOG_MEASURES`, in row order."""
    mask = (var["kind"] == "channel") & (var["measure"].isin(LOG_MEASURES))
    return var[mask].index.to_list()


def batch_labels(obs: pd.DataFrame, batch: str) -> pd.Series:
    """Return the batch of each cell as text.

    `PLATE_ROW` gives the plate row of the cell's well (e.g., `B`). `PLATE_COLUMN` gives the plate
    column of the cell's well, without zero padding (e.g., `2`). Any other `batch` names a column of
    `obs` (e.g., `well`), whose values are read as text. A blank value gives a missing batch. For
    `PLATE_ROW` and `PLATE_COLUMN`, `fouri.metadata.normalize_well` raises `ValueError` for a `well`
    value that is not a valid well name.

    Parameters
    ----------
    obs : pd.DataFrame
        The cell table, one row per cell (e.g., the `.obs` of the `standard_adata.h5ad` file). Must
        have a `well` column.
    batch : str
        The batch: `PLATE_ROW`, `PLATE_COLUMN`, or the name of a column of `obs`.

    Returns
    -------
    pd.Series
        The batch of each cell, with the index of `obs`, named `batch`.

    Raises
    ------
    ValueError
        If `batch` is not `PLATE_ROW` or `PLATE_COLUMN` and `obs` does not have a column named
        `batch`. The message names the column.
    """
    wells = obs["well"].astype("string")
    present = list(dict.fromkeys(wells))
    if batch == PLATE_ROW:
        return wells.map({well: normalize_well(well)[0] for well in present}).rename(batch)
    elif batch == PLATE_COLUMN:
        return wells.map({well: str(int(normalize_well(well)[1:])) for well in present}).rename(batch)
    else:
        try:
            labels = obs[batch].astype("string")
        except KeyError as e:
            raise ValueError(f"The cell table has no column named '{batch}'.") from e
        return labels.mask(_blank(labels)).rename(batch)


def condition_labels(obs: pd.DataFrame, keep: Sequence[str]) -> pd.Series:
    """Return the condition of each cell, from the values of the kept columns.

    The values of the columns in `keep` are read as text and joined in the order of `keep`,
    separated by `CONDITION_JOIN`. A cell with a blank value in any kept column has a missing
    condition. With `keep` empty, every cell has the condition `NO_CONDITION`.

    Parameters
    ----------
    obs : pd.DataFrame
        The cell table, one row per cell (e.g., the `.obs` of the `standard_adata.h5ad` file).
    keep : Sequence[str]
        The kept columns.

    Returns
    -------
    pd.Series
        The condition of each cell, with the index of `obs`.

    Raises
    ------
    ValueError
        If `obs` does not have a column in `keep`. The message names the missing columns.
    """
    if len(keep) == 0:
        return pd.Series(NO_CONDITION, index=obs.index)
    missing = [col for col in keep if col not in obs.columns]
    if missing:
        raise ValueError(
            f"The cell table does not have the following condition column(s): {', '.join(f'{m}' for m in missing)}"
        )
    selected = obs[keep].astype("string")
    selected = selected.apply(lambda column: column.mask(_blank(column)))
    return cast(pd.Series, selected.iloc[:, 0].str.cat(selected.iloc[:, 1:], sep=CONDITION_JOIN))


def _blank(values: pd.Series) -> pd.Series:
    return values.astype("string").str.strip().eq("").fillna(True).astype(bool)


def _known(conditions: pd.Series, batches: pd.Series) -> pd.Series:
    return conditions.notna() & batches.notna()


def conditions_in_batches(conditions: pd.Series, batches: pd.Series) -> pd.DataFrame:
    """Return the batches of each condition and whether the condition is used.

    A cell with a missing condition or a missing batch is excluded.

    Parameters
    ----------
    conditions : pd.Series
        The condition of each cell (`condition_labels`).
    batches : pd.Series
        The batch of each cell (`batch_labels`), with the index of `conditions`.

    Returns
    -------
    pd.DataFrame
        One row per condition, in natural order, with the columns `condition`, `batches` (a list of
        the condition's batches, in natural order), and `usable` (True for a used condition).
    """
    known = _known(conditions, batches)
    by_conditions = batches[known].groupby(conditions[known]).unique()

    rows: dict[str, list[Any]] = {"condition": [], "batches": [], "usable": []}
    for condition in sorted(by_conditions.index, key=natural_key):
        condition_batches = sorted(by_conditions[condition], key=natural_key)
        usable = len(condition_batches) >= 2
        rows["condition"].append(condition)
        rows["batches"].append(condition_batches)
        rows["usable"].append(usable)

    return pd.DataFrame(rows)


def used_conditions(conditions: pd.Series, batches: pd.Series) -> tuple[pd.DataFrame, npt.NDArray[np.bool]]:
    """Return the used conditions and whether each cell is a used cell.

    Parameters
    ----------
    conditions : pd.Series
        The condition of each cell (`condition_labels`).
    batches : pd.Series
        The batch of each cell (`batch_labels`), with the index of `conditions`.

    Returns
    -------
    used : pd.DataFrame
        One row per used condition, in natural order, with the columns `condition` and `batches` of
        `conditions_in_batches`.
    mask : npt.NDArray[np.bool]
        True for each used cell, in the order of `conditions`.
    """
    in_batches = conditions_in_batches(conditions, batches)
    usable = in_batches[in_batches["usable"]]
    usable = usable.reset_index(drop=True)
    mask = (conditions.isin(usable["condition"]) & _known(conditions, batches)).to_numpy(dtype=bool)
    usable = usable.drop(columns="usable")
    return usable, mask


def condition_shares(conditions: pd.Series, batches: pd.Series) -> pd.DataFrame:
    """Return the share of each batch's used cells in each used condition.

    The share of a condition in a batch is the fraction of that batch's used cells that are in the
    condition (e.g., 0.6 when 600 of a batch's 1,000 used cells are in the condition).

    Parameters
    ----------
    conditions : pd.Series
        The condition of each cell (`condition_labels`).
    batches : pd.Series
        The batch of each cell (`batch_labels`), with the index of `conditions`.

    Returns
    -------
    pd.DataFrame
        The shares, one row per batch with used cells and one column per used condition, both in
        natural order. The shares of a row sum to 1. NaN where the condition has no cell in the
        batch. The index is named `batch`.

    Notes
    -----
    The shares of a batch sum to 1, and a condition with no used cells in the batch has the share
    NaN.
    """
    _, mask = used_conditions(conditions, batches)
    cond_masked = conditions[mask]
    batches_masked = batches[mask]
    result = pd.crosstab(batches_masked, cond_masked, normalize="index")
    result = result.where(result > 0)
    result = result.reindex(
        labels=sorted(result.index, key=natural_key), columns=sorted(result.columns, key=natural_key)
    )
    result = result.rename_axis(index="batch", columns=None)
    return result


def uneven_conditions(shares: pd.DataFrame, groups: Sequence[Sequence[str]]) -> list[tuple[str, str, str]]:
    """List the conditions spread unevenly within each group of linked batches.

    Each condition is compared only among the batches of the condition's group of linked batches
    (`batch_groups`). A condition is spread unevenly when the condition's lowest share among those
    batches is under half the condition's highest share. A NaN share counts as 0. Of two batches
    with the same share, the first in the group's order is named.

    Parameters
    ----------
    shares : pd.DataFrame
        The share of each batch's used cells in each used condition, as returned by
        `condition_shares`.
    groups : Sequence[Sequence[str]]
        The groups of linked batches, as returned by `batch_groups`
        (e.g., `[["B02", "B09"], ["C02", "C09"]]`). Must be computed from the same conditions and
        batches as `shares`.

    Returns
    -------
    list[tuple[str, str, str]]
        The condition, the batch with the lowest share, and the batch with the highest share, for
        each condition spread unevenly, in column order. Both batches are in the condition's group.
    """
    group_memberships = [set(grp) for grp in groups]
    result = []
    for condition, column_shares in shares.items():
        condition_shares = column_shares[~pd.isna(column_shares)]
        batch_name = condition_shares.index[0]
        group = list(next(grp for g, grp in enumerate(groups) if batch_name in group_memberships[g]))
        column_shares = column_shares.loc[group]
        column_shares = column_shares.fillna(0)
        condition = str(condition)
        lowest_batch = str(column_shares.idxmin())
        highest_batch = str(column_shares.idxmax())
        lowest_share = column_shares.min()
        highest_share = column_shares.max()

        if lowest_share < highest_share / 2:
            result.append((condition, lowest_batch, highest_batch))
    return result


def batch_groups(conditions: pd.Series, batches: pd.Series) -> list[list[str]]:
    """Return the groups of linked batches.

    Parameters
    ----------
    conditions : pd.Series
        The condition of each cell (`condition_labels`).
    batches : pd.Series
        The batch of each cell (`batch_labels`), with the index of `conditions`.

    Returns
    -------
    list[list[str]]
        The batches of each group, in natural order. The groups are sorted in natural order of each
        group's first batch.

    Notes
    -----
    Two batches are in the same group when they are linked either directly or through other batches.
    For example, with the batch `plate row`, when the DMSO condition has cells in rows B and C, and
    nutlin has cells in rows C and E, rows B, C, and E form one group, even though no condition has
    cells in both B and E. `combat` corrects each group separately. A batch without any used cells
    is not in any group.
    """
    used, _ = used_conditions(conditions, batches)
    groups: list[set[str]] = []
    for row in used["batches"]:
        current = set(row)
        overlap = [g for g in groups if not g.isdisjoint(current)]
        not_overlap = [g for g in groups if g.isdisjoint(current)]
        groups = [*not_overlap, current.union(*overlap)]

    ordered = [sorted(g, key=natural_key) for g in groups]
    ordered = sorted(ordered, key=lambda g: natural_key(g[0]))
    return ordered


def batch_metrics(
    values: npt.NDArray[np.float64], features: Sequence[str], conditions: pd.Series, batches: pd.Series
) -> BatchMetrics | None:
    """Compute the batch effect metrics of the used cells, or None when no condition is used.

    The metrics are computed within each used condition, then averaged over the conditions, each
    condition weighted by the condition's number of used cells:

    - `shares`: for each feature, the between-batch sum of squares over the total sum of squares. 0
      for a feature whose total sum of squares is 0.
    - `classifier`: the balanced accuracy of a random forest of `CLASSIFIER_TREES` trees predicting
      the batch of each cell, averaged over `CLASSIFIER_FOLDS` shuffled stratified folds, with
      `random_state` 0 for the forest and the folds. At most `CLASSIFIER_CELLS` cells of the
      condition are drawn at random (`numpy.random.default_rng(0)`). A condition is scored only when
      every batch has at least `CLASSIFIER_FOLDS` cells drawn. Only the scored conditions are
      averaged.
    - `chance`: 1 over the condition's number of batches. Only the scored conditions are averaged.
      When no condition is scored, every used condition is averaged.

    `condition_median` is the median over the features of the between-condition sum of squares over
    the total sum of squares, computed over every used cell.

    Parameters
    ----------
    values : npt.NDArray[np.float64]
        The value of each feature for each cell, shaped (cells, features).
    features : Sequence[str]
        The feature names, one per column of `values`.
    conditions : pd.Series
        The condition of each cell (`condition_labels`), in the row order of `values`.
    batches : pd.Series
        The batch of each cell (`batch_labels`), with the index of `conditions`.

    Returns
    -------
    BatchMetrics | None
        The metrics. None when no condition is used.
    """
    used, is_used = used_conditions(conditions, batches)
    if used.empty:
        return None

    cell_values = values[is_used]
    cell_conditions = conditions[is_used].to_numpy()
    cell_batches = batches[is_used].to_numpy()

    score_sum = 0.0
    weight_total = 0
    chance_sum = 0.0
    all_chance_sum = 0.0
    shares_arr = np.zeros(len(features))
    classifier_by_condition: dict[str, float] = {}
    chance_by_condition: dict[str, float] = {}
    for condition in used["condition"]:
        in_condition = cell_conditions == condition
        condition_values = cell_values[in_condition]
        condition_batches = cell_batches[in_condition]
        cell_count = int(in_condition.sum())
        shares_arr += cell_count * _share_explained(condition_values, condition_batches)

        condition_chance = 1 / len(np.unique(condition_batches))
        all_chance_sum += cell_count * condition_chance
        score = _classifier_accuracy(condition_values, condition_batches)
        if score is not None:
            classifier_by_condition[str(condition)] = score
            chance_by_condition[str(condition)] = condition_chance
            chance_sum += cell_count * condition_chance
            score_sum += cell_count * score
            weight_total += cell_count

    shares_arr /= len(cell_values)
    if weight_total != 0:
        classifier: float | None = score_sum / weight_total
        chance = chance_sum / weight_total
    else:
        classifier = None
        chance = all_chance_sum / len(cell_values)
    batch_median = float(np.median(shares_arr))
    features_over = int((shares_arr > SHARE_OVER).sum())
    shares = pd.Series(shares_arr, index=list(features))
    top: list[str] = list(shares.nlargest(n=TOP_FEATURES).index)

    condition_median = float(np.median(_share_explained(cell_values, cell_conditions))) if len(used) > 1 else None

    return BatchMetrics(
        shares=shares,
        batch_median=batch_median,
        features_over=features_over,
        classifier=classifier,
        chance=chance,
        classifier_by_condition=pd.Series(classifier_by_condition, dtype=float),
        chance_by_condition=pd.Series(chance_by_condition, dtype=float),
        condition_median=condition_median,
        top=top,
    )


def _share_explained(values: npt.NDArray[np.float64], groups: npt.NDArray[Any]) -> npt.NDArray[np.float64]:
    # total sum of squares
    col_means = np.mean(values, axis=0)
    total_sos = np.sum((values - col_means) ** 2, axis=0)

    # between group sum of squares
    group_sos = np.zeros(values.shape[1])
    for label in np.unique(groups):
        rows = values[groups == label]
        count = len(rows)
        group_mean = np.mean(rows, axis=0)
        group_sos += count * (group_mean - col_means) ** 2

    result = np.zeros(total_sos.shape)
    np.divide(group_sos, total_sos, out=result, where=total_sos > 0)
    return result


def _classifier_accuracy(values: npt.NDArray[np.float64], batches: npt.NDArray[Any]) -> float | None:
    """Return the balanced accuracy of a random forest predicting batch, or None when not scored.

    At most `CLASSIFIER_CELLS` cells are drawn at random without replacement
    (`numpy.random.default_rng(0)`). The random forest (`sklearn.ensemble.RandomForestClassifier`)
    has `CLASSIFIER_TREES` trees. The balanced accuracy is averaged over `CLASSIFIER_FOLDS` shuffled
    stratified folds. The forest and the folds use `random_state` 0.

    Parameters
    ----------
    values : npt.NDArray[np.float64]
        The value of each feature for each cell, shaped (cells, features).
    batches : npt.NDArray[Any]
        The batch of each cell, in the row order of `values`.

    Returns
    -------
    float | None
        The mean balanced accuracy over the folds. None when a batch has fewer than
        `CLASSIFIER_FOLDS` cells drawn.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    if len(values) > CLASSIFIER_CELLS:
        rng = np.random.default_rng(0)
        sample = rng.choice(len(values), size=CLASSIFIER_CELLS, replace=False)
        sampled_values = values[sample]
        sampled_batches = batches[sample]
    else:
        sampled_values = values
        sampled_batches = batches

    _, counts = np.unique(sampled_batches, return_counts=True)
    _, orig_counts = np.unique(batches, return_counts=True)

    if np.min(counts) < CLASSIFIER_FOLDS or len(counts) < len(orig_counts):
        return None

    rf = RandomForestClassifier(CLASSIFIER_TREES, random_state=0, n_jobs=-1)
    kfold = StratifiedKFold(CLASSIFIER_FOLDS, shuffle=True, random_state=0)

    scores = cross_val_score(rf, sampled_values, sampled_batches, cv=kfold, scoring="balanced_accuracy")
    return float(np.mean(scores))


def why_not_combat(conditions: pd.Series, batches: pd.Series) -> str | None:
    """Return the message refusing batch correction when no condition is used, or None.

    The message names the batch by `batches.name` and states that differences between batches cannot
    be separated from biological differences.

    Parameters
    ----------
    conditions : pd.Series
        The condition of each cell (`condition_labels`).
    batches : pd.Series
        The batch of each cell (`batch_labels`), with the index of `conditions`, named as the batch.

    Returns
    -------
    str | None
        The message. None when at least one condition is used.
    """
    batch_name = str(batches.name)
    usable, _ = used_conditions(conditions, batches)
    if usable.empty:
        return (
            f"No two {batch_name}s share a condition, so differences between {batch_name}s cannot be separated "
            f"from biological differences. Correction by {batch_name} is not possible for this experiment."
        )
    return None


def _combat_group(
    values: npt.NDArray[np.float64], batches: pd.Series, conditions: pd.Series
) -> npt.NDArray[np.float64]:
    import scanpy

    obs = pd.get_dummies(conditions, drop_first=True, prefix="condition", dtype=float)
    covariates = list(obs.columns) or None

    obs["batch"] = batches.to_numpy()
    obs = obs.reset_index(drop=True)
    obs.index = obs.index.astype(str)
    adata = ad.AnnData(X=values, obs=obs)
    corrected = scanpy.pp.combat(adata, key="batch", covariates=covariates, inplace=False)

    return np.asarray(corrected, dtype=np.float64)


def combat(values: npt.NDArray[np.float64], batches: pd.Series, conditions: pd.Series) -> npt.NDArray[np.float64]:
    """Correct the used cells' values with ComBat, separately for each group of linked batches.

    Runs `scanpy.pp.combat` on the used cells of each group (`batch_groups`). The conditions are
    passed as dummy-coded covariates: one indicator column for each condition of the group except
    the first in sorted order. No covariate is passed for a group with a single condition.

    Parameters
    ----------
    values : npt.NDArray[np.float64]
        The value of each feature for each cell, shaped (cells, features).
    batches : pd.Series
        The batch of each cell (`batch_labels`), in the row order of `values`.
    conditions : pd.Series
        The condition of each cell (`condition_labels`), with the index of `batches`.

    Returns
    -------
    npt.NDArray[np.float64]
        The corrected values, shaped as `values`. NaN in every row other than the rows of the used
        cells.

    Notes
    -----
    Within a group, ComBat estimates the batch effects and condition effects together. In the
    example given in `batch_groups`, the difference between rows B and C is estimated on the DMSO
    cells, the difference between rows C and E on the nutlin cells, and the effect of nutlin on the
    cells of row C, which has both conditions. The differences between conditions are kept when a
    batch shifts every condition by the same amount (ComBat's model assumes that there is no
    interaction between batch and condition). A difference between conditions that varies between
    batches is partly removed as a batch effect. A lower `BatchMetrics.condition_median` after the
    correction than before indicates that differences between conditions were removed by the
    correction.

    Two groups have no condition in common, so a difference between the groups cannot be separated
    from a difference between conditions. Each group is corrected on its own and the difference
    between the groups is left as is.
    """
    _, mask = used_conditions(conditions, batches)
    groups = batch_groups(conditions, batches)
    result = np.full(values.shape, np.nan, dtype=np.float64)
    for group in groups:
        rows = mask & batches.isin(group).to_numpy()
        corrected = _combat_group(values[rows], batches[rows], conditions[rows])
        result[rows] = corrected

    return result


def correct_batches(
    exp: Experiment, batch: str, keep: Sequence[str] | None = None, log_intensities: bool = True
) -> None:
    """Correct batch effects in the cell table with ComBat and write the corrected z-scores.

    Reads the `standard_adata.h5ad` file and corrects the included cells. Every cell counts as
    included when `.obs` does not have an `included` column. The batch of each cell is read with
    `batch_labels` and the condition with `condition_labels`. `batch_labels` and `condition_labels`
    raise `ValueError` for a batch column or a kept column that `.obs` does not have. A cell with a
    blank value in the batch column or in a kept column is left out of the metrics and the
    correction. The wells with such cells are reported for each column, with the number of cells.
    The conditions that are not used are left out and reported with the number of cells. With more
    than one group of linked batches (`batch_groups`), each group is corrected separately and the
    groups are reported.

    ComBat (`combat`) runs on the included cells' values in the `fullest_df.csv` file for the
    features of `.X`, matched to the cells of `standard_adata.h5ad` by `well` and `label`. With
    `log_intensities`, `numpy.log1p` is applied to the features of `log_columns` before ComBat and
    `numpy.expm1` after. The derived features of `.X` (kind `derived` in `.var`) are then recomputed
    from the formulas in `.uns["derived_features"]`, in order, with `pandas.DataFrame.eval`. The
    formulas use the corrected values and the original values of the other columns of
    `fullest_df.csv`. A formula whose name is not a derived feature of `.X` is computed for use by
    later formulas only. A recomputed value that is NaN or infinite keeps ComBat's corrected value.
    A formula that raises `UndefinedVariableError` or `KeyError` is passed over. A derived feature
    of `.X` with such a formula keeps ComBat's corrected value for every cell. The number of cells
    that keep ComBat's corrected value is reported for each derived feature. Other errors in a
    formula are raised by `pandas.DataFrame.eval` (e.g., `SyntaxError`). Each feature is then
    z-scored with the mean and the sample SD of the included cells' values in `fullest_df.csv`, as
    for `.X`.

    The batch effect metrics (`batch_metrics`) are computed on `.X` (before), on the corrected
    z-scores (after), and on a reference. The reference is ComBat run on the same values with the
    batches shuffled within each used condition (`numpy.random.default_rng(0)`), converted to
    z-scores as above without a report, and scored against the shuffled batches. Each condition
    spread unevenly within the condition's group of linked batches (`uneven_conditions`) is
    reported. A before `classifier` at most `NEAR_CHANCE` above `chance` is reported with the
    statement that batch correction is not recommended. The correction continues after these
    reports.

    Writes the corrected z-scores to the layer `fouri.io.COMBAT_LAYER` and the record of the
    correction to `.uns["batch_effects"]` of the `standard_adata.h5ad` file. Then, when the
    `standard_adata_sub.h5ad` file exists and was drawn from the current cell table
    (`fouri.adata.is_current_subsample`), writes the same layer to the subsample, each row matched
    by `well` and `label`. A subsample drawn from an earlier cell table, or without a cell table id,
    is unchanged. Reports after the write that the corrected values were not written to the
    subsample. The layout of the layer and of `.uns["batch_effects"]` is in the module's `Notes`.
    Reports the number of cells corrected, the before and after `batch_median`, `features_over`,
    `classifier`, and `condition_median`, the reference's `classifier`, and the `chance`.

    `fouri.adata.check_subsample` raises `ValueError` when the subsample exists and the cell table
    does not have a cell table id. A cell (`well` and `label`) or an `.X` feature of
    `standard_adata.h5ad` that `fullest_df.csv` does not have raises `ValueError`, with a message
    saying to run Build cell table again. A missing `standard_adata.h5ad` or `fullest_df.csv` file
    raises `FileNotFoundError`. Every refusal occurs before a file is written.

    Parameters
    ----------
    exp : Experiment
        The Experiment that holds the cell table files.
    batch : str
        The batch, as taken by `batch_labels`: `PLATE_ROW`, `PLATE_COLUMN`, or an `.obs` column
        (e.g., `well`).
    keep : Sequence[str] | None, default=None
        The kept columns of `.obs`. None for `default_keep(exp)`. Empty puts every cell in the
        condition `NO_CONDITION`.
    log_intensities : bool, default=True
        If True, the features of `log_columns` are log-transformed with `numpy.log1p` before ComBat.

    Raises
    ------
    ValueError
        If no condition is used (`why_not_combat`). The message names the batch.
    """
    adata_path = io.adata_path(exp)
    cells = ad.read_h5ad(adata_path)
    included = (
        cells.obs["included"].to_numpy(dtype=np.bool)
        if "included" in cells.obs.columns
        else np.full(len(cells.obs), fill_value=True, dtype=np.bool)
    )
    obs = cast(pd.DataFrame, cells.obs)
    included_obs = obs[included]
    keep = list(keep) if keep is not None else default_keep(exp)

    batches = batch_labels(included_obs, batch)
    conditions = condition_labels(included_obs, keep)

    used, mask = used_conditions(conditions, batches)
    blank = ~_known(conditions, batches).to_numpy(dtype=bool)
    left_counts = conditions[~mask & ~blank].value_counts().to_dict()
    blank_wells = _blank_wells(included_obs, blank)
    blank_columns = {batch: batches.isna().to_numpy(dtype=bool)} | {
        column: _blank(included_obs[column]).to_numpy(dtype=bool) for column in keep
    }

    cells_values = np.asarray(cells.X, dtype=np.float64)
    cells_values = cells_values[included]

    before = batch_metrics(cells_values, list(cells.var_names), conditions, batches)

    why = why_not_combat(conditions, batches)
    if why is not None:
        raise ValueError(why)

    subsampled_path = adata_sub_path(exp)
    subsampled: ad.AnnData | None = None
    stale_subsample = False
    if subsampled_path.exists():
        found = ad.read_h5ad(subsampled_path)
        if cells.uns.get("cell_table", {}).get("id") is None or is_current_subsample(cells.uns, found.uns):
            check_subsample(cells.uns, found.uns)
            subsampled = found
            sub_obs = cast(pd.DataFrame, subsampled.obs)
            full_keys = pd.MultiIndex.from_frame(obs[["well", "label"]])
            sub_keys = pd.MultiIndex.from_frame(sub_obs[["well", "label"]])
            matching = full_keys.get_indexer(sub_keys)
        else:
            stale_subsample = True
    var = cast(pd.DataFrame, cells.var)
    log_cols = log_columns(var)
    formulas = cast(pd.DataFrame, cells.uns["derived_features"])
    original = _original_table(exp, cells).loc[included].reset_index(drop=True)
    combat_input = original[cells.var_names].to_numpy(dtype=np.float64)
    if log_intensities:
        logged = cells.var_names.isin(log_cols)
        combat_input[:, logged] = np.log1p(combat_input[:, logged])

    for column, column_blank in blank_columns.items():
        wells = _blank_wells(included_obs, column_blank)
        if wells:
            say(
                "The following wells have been excluded from batch correction because they have no value in "
                f"{column}: {', '.join(f'{well} ({count:,} cells)' for well, count in wells.items())}."
            )
    if left_counts:
        say(
            f"The following conditions were left out and not corrected because they are in one {batch} "
            f"only: {', '.join(f'{k} ({v:,} cells)' for k, v in left_counts.items())}."
        )

    groups = batch_groups(conditions, batches)
    if len(groups) > 1:
        say(
            f"The following groups of {batch}s do not share any condition, so each was corrected on its own. "
            "The differences between these groups were left as they are: "
            f"{'; '.join(f'({", ".join(grp)})' for grp in groups)}."
        )
    shares = condition_shares(conditions, batches)
    uneven = uneven_conditions(shares, groups)
    filled_shares = shares.fillna(0.0)
    for condition, lowest, highest in uneven:
        low_share = cast(float, filled_shares.loc[lowest, condition])
        high_share = cast(float, filled_shares.loc[highest, condition])
        say(
            f"{condition} is {low_share:.0%} of {batch} {lowest}'s cells but "
            f"{high_share:.0%} of {batch} {highest}'s cells. With conditions spread this unevenly, "
            "ComBat may make the conditions appear further apart than they really are."
        )
    if before is not None and before.classifier is not None and before.classifier - before.chance <= NEAR_CHANCE:
        say(
            f"The classifier's prediction of {batch} is {before.classifier:.0%}. Pure chance is "
            f"{before.chance:.0%}. Batch correction is not recommended."
        )
    corrected_values, corrected_counts = _to_zscores(
        combat(combat_input, batches, conditions), original, var, formulas, log_intensities
    )

    if corrected_counts:
        say(
            "Kept ComBat's own correction where the value could not be recomputed:\n"
            f"{'\n'.join(f'{name}: {count:,} cells' for name, count in corrected_counts.items())}\n"
        )

    after = batch_metrics(corrected_values, list(cells.var_names), conditions, batches)
    adjusted = pd.DataFrame(corrected_values[mask] - cells_values[mask], columns=list(cells.var_names))
    adjustment = adjusted.groupby(batches[mask].to_numpy()).mean()
    adjustment = adjustment.reindex(sorted(adjustment.index.to_list(), key=natural_key))

    shuffled = _shuffled_batches(conditions, batches)
    corrected_ref, _ = _to_zscores(
        combat(combat_input, shuffled, conditions), original, var, formulas, log_intensities
    )
    reference = batch_metrics(corrected_ref, list(cells.var_names), conditions, shuffled)

    corrected = np.full(cells.shape, np.nan, dtype=np.float64)
    corrected[included] = corrected_values
    cells.layers[io.COMBAT_LAYER] = corrected

    log_transformed = log_cols if log_intensities else []
    cells.uns["batch_effects"] = {
        "batch": batch,
        "keep": keep,
        "log_transformed": log_transformed,
        "conditions": used["condition"].to_list(),
        "left_out": list(left_counts.keys()),
        "blank_wells": blank_wells,
        "groups": {
            "batches": [batch for group in groups for batch in group],
            "values": np.repeat(np.arange(len(groups)), [len(g) for g in groups]),
        },
        "shares": {
            "batches": shares.index.to_list(),
            "conditions": shares.columns.to_list(),
            "values": shares.to_numpy(),
        },
        "adjustment": {
            "batches": adjustment.index.to_list(),
            "features": adjustment.columns.to_list(),
            "values": adjustment.to_numpy(),
        },
        "uneven": uneven,
        "before": _metrics_entry(before),
        "after": _metrics_entry(after),
        "reference": _metrics_entry(reference),
    }
    with io.written_whole(adata_path) as partial:
        cells.write_h5ad(partial)
    if subsampled is not None:
        subsampled.layers[io.COMBAT_LAYER] = corrected[matching]
        with io.written_whole(subsampled_path) as partial:
            subsampled.write_h5ad(partial)
    if stale_subsample:
        say(
            f"{subsampled_path.name} was made from an earlier cell table, so its corrected values were not written. "
            "Run Embedding with Overwrite to make a new subsample."
        )

    message = (
        f"Corrected {mask.sum():,} cells by {batch}{' on log intensities' if log_transformed else ''}"
        f"{f', keeping column(s): {", ".join(keep)}' if keep else ''}."
    )
    if before is not None and after is not None and reference is not None:
        message += f"\nmedian share explained by {batch}: {before.batch_median:.2%} -> {after.batch_median:.2%}."
        message += f"\nfeatures over {SHARE_OVER:.0%}: {before.features_over} -> {after.features_over}."

        if before.classifier is not None and after.classifier is not None and reference.classifier is not None:
            message += (
                f"\nbatches told apart in {before.classifier:.2%} -> {after.classifier:.2%} of cells "
                f"(ComBat on shuffled batches {reference.classifier:.2%}, chance {before.chance:.2%})."
            )
        if before.condition_median is not None and after.condition_median is not None:
            message += f"\nCondition: median {before.condition_median:.2%} -> {after.condition_median:.2%}."

        message += "\n"

    say(message)


def _original_table(exp: Experiment, cells: ad.AnnData) -> pd.DataFrame:
    fullest = pd.read_csv(fullest_df_path(exp))
    fullest_idx = pd.MultiIndex.from_frame(fullest[["well", "label"]])
    cells_idx = pd.MultiIndex.from_frame(cast(pd.DataFrame, cells.obs[["well", "label"]]))
    positions = fullest_idx.get_indexer(cells_idx)
    if not cells.var_names.isin(fullest.columns).all() or np.any(positions == -1):
        # There are keys in cells adata that are missing from the fullest df (rerun) or
        # There are features in cells adata that are missing from the fullest df (also a rerun)
        raise ValueError(
            "standard_adata.h5ad contains cells or features that fullest_df.csv does not have. Rerun Build cell table."
        )
    fullest = fullest.iloc[positions].reset_index(drop=True)
    return fullest


def _to_zscores(
    corrected: npt.NDArray[np.float64],
    original: pd.DataFrame,
    var: pd.DataFrame,
    formulas: pd.DataFrame,
    log_intensities: bool,
) -> tuple[npt.NDArray[np.float64], dict[str, int]]:
    mean = original[var.index].mean().to_numpy()
    sd = original[var.index].std().to_numpy()
    log_cols = log_columns(var)

    own_units = corrected.copy()
    if log_intensities:
        mask = var.index.isin(log_cols)
        own_units[:, mask] = np.expm1(own_units[:, mask])

    working = original.copy()
    working[var.index] = own_units
    with_corrected = ~np.isnan(corrected).all(axis=1)  # a row that is not entirely NaN
    derived = set(var[var["kind"] == "derived"].index)

    counts: dict[str, int] = {}
    for name, formula in formulas.itertuples(index=False):
        try:
            evaluated = working.eval(formula)
        except (pd.errors.UndefinedVariableError, KeyError):
            if name in derived:
                counts[name] = int(with_corrected.sum())
            continue
        if name in derived:
            values = np.asarray(evaluated, dtype=np.float64)
            finite = np.isfinite(values)
            finite_corrected = finite & with_corrected
            working.loc[finite_corrected, name] = values[finite_corrected]
            count = int((with_corrected & ~finite).sum())
            if count > 0:
                counts[name] = count
        else:
            working[name] = evaluated

    result = (working[var.index].to_numpy(dtype=np.float64) - mean) / sd
    return result, counts


def _metrics_entry(metrics: BatchMetrics | None) -> dict[str, Any]:
    if metrics is None:
        return {}
    result: dict[str, Any] = {
        "batch_median": metrics.batch_median,
        "features_over": metrics.features_over,
        "chance": metrics.chance,
        "top": metrics.top,
        "classifier_by_condition": {
            "conditions": metrics.classifier_by_condition.index.to_list(),
            "values": metrics.classifier_by_condition.to_numpy(),
        },
        "chance_by_condition": {
            "conditions": metrics.chance_by_condition.index.to_list(),
            "values": metrics.chance_by_condition.to_numpy(),
        },
        "features": metrics.shares.index.to_list(),
        "shares": metrics.shares.to_numpy(),
    }
    if metrics.classifier is not None:
        result["classifier"] = metrics.classifier
    if metrics.condition_median is not None:
        result["condition_median"] = metrics.condition_median
    return result


def _shuffled_batches(conditions: pd.Series, batches: pd.Series) -> pd.Series:
    shuffled = batches.copy()
    rng = np.random.default_rng(0)
    used, _ = used_conditions(conditions, batches)
    known = _known(conditions, batches)
    for condition in used["condition"]:
        in_condition = ((conditions == condition).fillna(False) & known).to_numpy(dtype=bool)
        permuted = rng.permutation(batches[in_condition].to_numpy())
        shuffled[in_condition] = permuted
    return shuffled


def _blank_wells(obs: pd.DataFrame, blank: npt.NDArray[np.bool]) -> dict[str, int]:
    counts = obs["well"].astype(str)[blank].value_counts()
    return {str(well): int(counts[well]) for well in sorted(counts.index, key=plate_sort_key)}


def default_keep(exp: Experiment) -> list[str]:
    """List the `.obs` names of the condition columns not blank in at least one well."""
    return [
        col_obs
        for col, col_obs in zip(exp.metadata_columns, metadata_obs_columns(exp), strict=True)
        if col in exp.condition_columns
        and any((val := meta.get(col)) is not None and str(val).strip() != "" for meta in exp.well_metadata.values())
    ]
