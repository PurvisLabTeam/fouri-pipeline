"""Subsampling, feature ranking, and PHATE and UMAP embedding for the Embedding step.

`subsample` draws a subsample of the included cells of the cell table and writes the
`standard_adata_sub.h5ad` file, through `draw_subsample` and `write_subsample`. `rank_features`
ranks the features of a subsample. `embed` computes a single PHATE or UMAP embedding. `make_runs`
builds the runs of a grid of settings. `embed_grid` ranks the features once, computes the embedding
of each run in spawned processes, and saves the embeddings. `check_ranking` and `check_runs` check
the settings of a ranking and of a list of runs. `run_key` returns the embedding key of a run.

Notes
-----
The chosen features (`chosen`) are the features whose values define the neighbors of each cell in
the ranking (`rank_features`). Each embedding uses the `top_n` best-ranked chosen features: those
with the lowest Laplacian scores. A cell has corrected values when the cell's row of the layer
`COMBAT_LAYER` (the ComBat-corrected z-scores written by Batch effects, `fouri.batch`) does not
contain NaN.

The `standard_adata_sub.h5ad` file (`fouri.io.adata_sub_path`) has one observation per subsampled
cell, grouped by sample (`sample_ID`). Each cell has the observation name, the `.obs` row, the `.X`
row, and the layer rows of the `standard_adata.h5ad` file (`fouri.adata`). `.var` and `.uns` are
those of the `standard_adata.h5ad` file, with these entries added:

- `.uns["subsample"]`: a dict with the keys `cell_table` (the cell table id of the
  `standard_adata.h5ad` file), `cells_per_sample` (the number of cells drawn from each sample), and
  `seed` (the random seed of the subsample). Added by `draw_subsample`.
- `.obsm[<key>]`: the coordinates of an embedding, shaped (cells, dims), keyed by embedding key.
  NaN for a cell not embedded. Added by `embed_grid`.
- `.uns["embeddings"][<key>]`: the record of an embedding, keyed by embedding key. Added by
  `embed_grid`.

An embedding record is a dict with the keys:

- `method`: the embedding method, a `Method` value.
- `dims`: the number of dimensions.
- `top_n`: the number of chosen features embedded.
- `settings`: the keyword arguments passed to `phate.PHATE` or `umap.UMAP`.
- `chosen`: the chosen features, in the order given.
- `samples`: the sample IDs with at least one embedded cell, sorted.
- `ranking_k`: the number of neighbors of each cell in the ranking.
- `seed`: the random seed of the embedding.
- `values`: `original` for the z-scores in `.X`, or `combat` for the ComBat-corrected z-scores. A
  record without `values` is read as `original`.
- `features`: the features embedded, best-ranked first.
- `scores`: the Laplacian score of each feature of `features`, as a float array.

An embedding key is `X_<method>_<dims>d_top<top_n>`, `<method>` in lowercase, followed by
`_<name><value>` for each setting, sorted by setting name (e.g.,
`X_phate_3d_top10_decay40_gamma1_knn80_n_pca100_tauto`). `run_key` builds the key. `embed_grid`
appends `_2`, `_3`, and so on to a key in use by an embedding with other inputs.

A new subsample replaces the file, every embedding included. Batch effects writes the layer
`COMBAT_LAYER` into a file drawn from the current cell table. Build cell table removes the layer
(`fouri.adata.build_adata`). Writes use `fouri.io.written_whole` for atomic writes.
"""

import functools
import itertools
import typing
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import anndata as ad
import numpy as np
import numpy.typing as npt
import pandas as pd
from delve import feature_select
from sketchKH import sketch

from fouri.config import Experiment
from fouri.io import COMBAT_LAYER, adata_path, adata_sub_path, written_whole
from fouri.parallel import Dropped, Failed, check_results, parallel_map
from fouri.report import say

EMBED_MEM_PER_WORKER = 3e9
MIN_RANKING_K = 4


class Method(StrEnum):
    """Dimensionality reduction methods for an embedding.

    Each member's value is the method's name in an embedding record and in the saved embedding
    set-up (`fouri.embedding_setup`).

    Attributes
    ----------
    PHATE : , default="PHATE"
        PHATE, computed with `phate.PHATE`.
    UMAP : , default="UMAP"
        UMAP, computed with `umap.UMAP`.
    """

    PHATE = "PHATE"
    UMAP = "UMAP"


def subsample(exp: Experiment, cells_per_sample: int = 2000, seed: int = 42) -> ad.AnnData:
    """Draw a subsample of the included cells of the cell table and write the subsample file.

    Draws the subsample with `draw_subsample`, which raises `ValueError` for a cell table without a
    cell table id or a sample without any included cell. Writes the subsample to the
    `standard_adata_sub.h5ad` file with `write_subsample`. The layout of the file is in the module's
    `Notes`.

    Parameters
    ----------
    exp : Experiment
        The Experiment that holds the cell table.
    cells_per_sample : int, default=2000
        The number of cells drawn from each sample. Lowered to the smallest number of included cells
        in a sample.
    seed : int, default=42
        The random seed of the kernel herding.

    Returns
    -------
    ad.AnnData
        The subsample written to the `standard_adata_sub.h5ad` file.
    """
    subsampled = draw_subsample(exp, cells_per_sample=cells_per_sample, seed=seed)
    write_subsample(exp, subsampled)
    return subsampled


def write_subsample(exp: Experiment, subsampled: ad.AnnData) -> None:
    """Write a subsample to the `standard_adata_sub.h5ad` file and report sample and cell counts."""
    with written_whole(adata_sub_path(exp)) as partial:
        subsampled.write_h5ad(partial)
    samples = subsampled.obs["sample_ID"].nunique()
    say(f"Wrote subsampled dataframe with {samples} samples and {subsampled.n_obs:,} cells.")


def draw_subsample(exp: Experiment, cells_per_sample: int = 2000, seed: int = 42) -> ad.AnnData:
    """Draw a subsample of the included cells of the cell table, without writing a file.

    Reads the `standard_adata.h5ad` file. The included cells are the cells with `included` True in
    `.obs`, or every cell when `.obs` does not have an `included` column. From each sample
    (`sample_ID`), draws `cells_per_sample` included cells by kernel herding (`sketchKH.sketch`) on
    the z-scores in `.X`. When a sample has fewer included cells than `cells_per_sample`, the number
    of included cells of the smallest sample is drawn from every sample, with a message naming that
    sample.

    Parameters
    ----------
    exp : Experiment
        The Experiment that holds the cell table.
    cells_per_sample : int, default=2000
        The number of cells drawn from each sample.
    seed : int, default=42
        The random seed of the kernel herding.

    Returns
    -------
    ad.AnnData
        The subsample, with the entries of the `standard_adata.h5ad` file for the cells drawn and
        `.uns["subsample"]`, in the layout given in the module's `Notes`.

    Raises
    ------
    ValueError
        If the `standard_adata.h5ad` file does not have a cell table id (the message says to build
        the cell table again), or a sample of the cell table does not have any included cell (the
        message names the samples). The checks run before any cell is drawn.
    """
    rpath = adata_path(exp)
    adata = ad.read_h5ad(rpath)
    adata_id = adata.uns.get("cell_table", {}).get("id")
    if adata_id is None:
        raise ValueError("The adata cell table was built by an older version. Build the cell table again.")

    selected = adata if "included" not in adata.obs.columns else adata[adata.obs["included"]]
    adata_samples = set(adata.obs["sample_ID"])
    selected_samples = set(selected.obs["sample_ID"])
    if adata_samples != selected_samples:
        missing_samples = sorted(str(s) for s in (adata_samples - selected_samples))
        raise ValueError(
            "The following samples have no cells left after filters so they cannot be subsampled. "
            "Either change the filters on the Filters page, or leave the sample(s) out of the experiment: "
            f"{', '.join(missing_samples)}"
        )
    cells_per_sample_actual = selected.obs["sample_ID"].value_counts()
    min_cells = cells_per_sample_actual.min()
    min_cells_sample = typing.cast(int, cells_per_sample_actual.idxmin())
    if min_cells < cells_per_sample:
        say(f"Subsampling to {min_cells} cells because sample {min_cells_sample} only has that many cells.")
        cells_per_sample = min_cells
    _, subsampled = sketch(
        selected, sample_set_key="sample_ID", num_subsamples=cells_per_sample, frequency_seed=seed, n_jobs=-1
    )
    subsampled.uns["subsample"] = {
        "cell_table": adata.uns["cell_table"]["id"],
        "cells_per_sample": cells_per_sample,
        "seed": seed,
    }
    return typing.cast(ad.AnnData, subsampled)


def check_ranking(
    adata: ad.AnnData, features: Sequence[str], samples: Sequence[int] | None, k: int, values: str
) -> None:
    """Require the features, samples, `k`, and `values` of a ranking to be valid for a subsample.

    `ValueError` is raised for a `values` that is not `original` or `combat`, `combat` with a
    subsample without the layer `COMBAT_LAYER`, a feature of `features` not in `adata.var_names`
    (the message names the features), or `samples` without any cell (the message names the
    samples). With `combat`, `ValueError` is also raised when no cell of `samples` has corrected
    values. The message names the samples with corrected values, or says that no cell of the
    subsample has corrected values.

    Parameters
    ----------
    adata : ad.AnnData
        The subsample, as read from the `standard_adata_sub.h5ad` file.
    features : Sequence[str]
        The chosen features, whose values define the neighbors of each cell.
    samples : Sequence[int] | None
        The sample IDs of the cells ranked. None for every cell.
    k : int
        The number of neighbors of each cell. Must be at least `MIN_RANKING_K` and below the number
        of cells ranked.
    values : str
        The values ranked: `original` for the z-scores in `.X`, or `combat` for the ComBat-corrected
        z-scores in the layer `COMBAT_LAYER`.

    Raises
    ------
    ValueError
        If `k` is below `MIN_RANKING_K` or not below the number of cells ranked: the cells of
        `samples`, only those with corrected values for `combat`. The message gives the number of
        cells ranked.
    """
    matrix = _values(adata, values)
    _check_features(adata, features)
    if values == "combat":
        _check_corrected(adata, samples)
    chosen = matrix[_sample_mask(adata, samples)]
    cells = int(_has_values(chosen).sum()) if values == "combat" else len(chosen)
    if not MIN_RANKING_K <= k < cells:
        raise ValueError(
            f"ranking_k must be at least {MIN_RANKING_K} and below the number of cells ranked ({cells}). "
            f"The value given is {k}."
        )


def check_runs(runs: Sequence["Run"], chosen: Sequence[str]) -> None:
    """Require the `top_n` of each run to be from 1 to the number of distinct chosen features.

    Parameters
    ----------
    runs : Sequence["Run"]
        The runs to check.
    chosen : Sequence[str]
        The chosen features. A feature listed multiple times is counted once.

    Raises
    ------
    ValueError
        If the `top_n` of a run is below 1 or above the number of distinct features in `chosen`. The
        message lists the embedding keys of those runs.
    """
    features = len(set(chosen))
    out_of_range = [run for run in runs if not 1 <= run.top_n <= features]
    if out_of_range:
        raise ValueError(
            f"A run can use 1 to {features} features, but these ask for something else:"
            + "".join(f"\n{run_key(run)}" for run in out_of_range)
            + "\n"
        )


def rank_features(
    adata: ad.AnnData,
    features: Sequence[str],
    samples: Sequence[int] | None = None,
    k: int = 100,
    values: str = "original",
) -> pd.Series:
    """Rank every feature of a subsample by the Laplacian score on the neighbor graph of `features`.

    Checks the settings with `check_ranking`, which raises `ValueError` for invalid settings. Builds
    a k-nearest-neighbor graph of the cells of `samples` on the values of `features`. Scores every
    feature of `adata.var_names` on that graph by the Laplacian score (He, Cai, and Niyogi, 2005),
    with delve's `feature_select`. A lower score means a feature's values vary more smoothly
    between neighboring cells. With `combat`, the cells without corrected values are left out.

    Parameters
    ----------
    adata : ad.AnnData
        The subsample, as read from the `standard_adata_sub.h5ad` file.
    features : Sequence[str]
        The chosen features, whose values define the neighbors of each cell in the ranking.
    samples : Sequence[int] | None, default=None
        The sample IDs of the cells ranked. None for every cell.
    k : int, default=100
        The number of neighbors of each cell. Must be at least `MIN_RANKING_K` and below the number
        of cells ranked.
    values : str, default="original"
        The values ranked: `original` for the z-scores in `.X`, or `combat` for the ComBat-corrected
        z-scores in the layer `COMBAT_LAYER`.

    Returns
    -------
    pd.Series
        The Laplacian score of each feature, named `score`, indexed by feature name, sorted from the
        lowest score.
    """
    check_ranking(adata, features, samples, k, values)
    matrix = _values(adata, values)[_sample_mask(adata, samples)]
    if values == "combat":
        matrix = matrix[_has_values(matrix)]
    selected_features = feature_select(
        matrix, feature_names=adata.var_names.to_numpy(), dyn_feats=features, k=k, n_jobs=-1
    )
    return pd.Series(selected_features["DELVE"], name="score")


def embed(
    path: str | Path,
    method: Method,
    features: Sequence[str],
    *,
    samples: Sequence[int] | None = None,
    dims: int = 3,
    settings: Mapping[str, typing.Any] | None = None,
    seed: int = 42,
    values: str = "original",
) -> npt.NDArray[np.float64]:
    """Compute a single PHATE or UMAP embedding of the cells of a subsample file.

    Reads the subsample file at `path`. `ValueError` is raised for a feature of `features` not in
    the file, `samples` without any cell, a `values` that is not `original` or `combat`, and, with
    `combat`, a file without the layer `COMBAT_LAYER` or no cell of `samples` with corrected values.
    With `combat`, the cells without corrected values are left out.

    Fits `phate.PHATE` or `umap.UMAP` to the values of `features` for the cells of `samples`, with
    `n_components` set to `dims`, `random_state` set to `seed`, `n_jobs` set to 1, and `settings`.
    PHATE runs with `verbose` set to 0. The fit runs with every BLAS and OpenMP thread pool limited
    to one thread (`threadpoolctl.threadpool_limits`).

    Parameters
    ----------
    path : str | Path
        The path to the subsample file (e.g., the `standard_adata_sub.h5ad` file).
    method : Method
        The embedding method.
    features : Sequence[str]
        The features embedded.
    samples : Sequence[int] | None, default=None
        The sample IDs of the cells embedded. None for every cell.
    dims : int, default=3
        The number of dimensions of the embedding. Must be 2 or 3.
    settings : Mapping[str, typing.Any] | None, default=None
        The keyword arguments passed to `phate.PHATE` or `umap.UMAP` (e.g., `{"knn": 80}`). None for
        no setting. Must not contain `n_components`, `random_state`, or `n_jobs`, nor `verbose` for
        PHATE.
    seed : int, default=42
        The random seed of the embedding.
    values : str, default="original"
        The values embedded: `original` for the z-scores in `.X`, or `combat` for the
        ComBat-corrected z-scores in the layer `COMBAT_LAYER`.

    Returns
    -------
    npt.NDArray[np.float64]
        The coordinates of each cell of the file, in file order, shaped (cells, `dims`). NaN for a
        cell not embedded.

    Raises
    ------
    ValueError
        If `dims` is not 2 or 3, checked before the file is read, or `method` is neither `PHATE`
        nor `UMAP`.
    """
    if dims not in (2, 3):
        raise ValueError(f"Invalid number of dimensions: {dims}. Choose either 2 or 3.")

    path = Path(path)
    adata = ad.read_h5ad(path)
    _check_features(adata, features)
    if values == "combat":
        _check_corrected(adata, samples)
    mask = _sample_mask(adata, samples)
    columns = adata.var_names.get_indexer(pd.Index(features))
    selected = _values(adata, values)[np.ix_(mask, columns)]
    rows = np.flatnonzero(mask)
    if values == "combat":
        kept = _has_values(selected)
        selected, rows = selected[kept], rows[kept]

    settings = settings if settings is not None else {}
    match method:
        case Method.PHATE:
            import phate

            model = phate.PHATE(
                n_components=dims,
                random_state=seed,
                verbose=0,
                n_jobs=1,
                **settings,
            )
        case Method.UMAP:
            import umap

            model = umap.UMAP(n_components=dims, random_state=seed, n_jobs=1, **settings)
        case _:
            raise ValueError(f"Unknown embedding method: {method}")

    from threadpoolctl import threadpool_limits

    with threadpool_limits(1):
        results = model.fit_transform(selected)

    final = np.full((adata.n_obs, dims), np.nan)
    final[rows] = results
    return final


def _check_features(adata: ad.AnnData, features: Sequence[str]) -> None:
    not_in_file = [name for name in features if name not in adata.var_names]
    if not_in_file:
        raise ValueError(
            "The following features were selected for ranking but do not exist in the anndata file:"
            + "".join(f"\n{name}" for name in not_in_file)
            + "\n"
        )


def _sample_mask(adata: ad.AnnData, samples: Sequence[int] | None) -> npt.NDArray[np.bool]:
    if samples is None:
        return np.ones(adata.n_obs, dtype=bool)
    cells = adata.obs["sample_ID"].isin(samples).to_numpy()
    if not np.any(cells):
        raise ValueError(f"Selecting on the following samples gave 0 cells: {', '.join(map(str, samples))}")
    return cells


def _values(adata: ad.AnnData, values: str) -> npt.NDArray[np.float64]:
    if values == "original":
        return np.asarray(adata.X, dtype=np.float64)
    elif values == "combat":
        if COMBAT_LAYER not in adata.layers:
            raise ValueError(
                "The subsample has no ComBat-corrected values. Run Batch effects or embed the original values."
            )
        return np.asarray(adata.layers[COMBAT_LAYER], dtype=np.float64)
    else:
        raise ValueError(f"Unrecognized value type: {values}. Must be one of 'original' or 'combat'.")


def _check_corrected(adata: ad.AnnData, samples: Sequence[int] | None) -> None:
    has_values = _has_values(_values(adata, "combat"))
    chosen = _sample_mask(adata, samples)
    if has_values[chosen].any():
        return
    sample_ids = adata.obs["sample_ID"].to_numpy()
    with_values = sorted({int(sample) for sample in sample_ids[has_values]})
    if not with_values:
        raise ValueError("No cell of the subsample has ComBat-corrected values. Embed the original values.")
    empty = sorted({int(sample) for sample in sample_ids[chosen]})
    raise ValueError(
        f"No cell of sample{'s' if len(empty) > 1 else ''} {', '.join(map(str, empty))} has ComBat-corrected "
        f"values. Samples with corrected values: {', '.join(map(str, with_values))}. Choose among them, or embed "
        "the original values."
    )


def _has_values(matrix: npt.NDArray[np.float64]) -> npt.NDArray[np.bool]:
    return ~np.isnan(matrix).any(axis=1)


@dataclass(frozen=True)
class Run:
    """Settings for a single PHATE or UMAP embedding.

    Attributes
    ----------
    method : Method
        The embedding method.
    dims : int
        The number of dimensions. Must be 2 or 3.
    top_n : int
        The number of best-ranked chosen features embedded.
    settings : Mapping[str, typing.Any]
        The keyword arguments passed to `phate.PHATE` or `umap.UMAP` (e.g., `{"knn": 80}`).
    """

    method: Method
    dims: int
    top_n: int
    settings: Mapping[str, typing.Any]


def make_runs(
    method: Method,
    dims: Sequence[int],
    top_n: Sequence[int],
    settings: Mapping[str, Sequence[typing.Any]],
) -> list[Run]:
    """Build a run for every combination of dimensions, `top_n`, and setting values.

    Parameters
    ----------
    method : Method
        The embedding method of every run.
    dims : Sequence[int]
        The numbers of dimensions.
    top_n : Sequence[int]
        The numbers of best-ranked chosen features embedded.
    settings : Mapping[str, Sequence[typing.Any]]
        The values of each setting, keyed by the keyword argument of `phate.PHATE` or `umap.UMAP`
        (e.g., `{"knn": [5, 80], "t": ["auto"]}`).

    Returns
    -------
    list[Run]
        One run per combination, ordered by `dims`, then by `top_n`, then by the setting values, the
        values of the last setting varying fastest. Empty if `dims`, `top_n`, or the values of a
        setting are empty.
    """
    names = list(settings)
    combinations = [dict(zip(names, values, strict=True)) for values in itertools.product(*settings.values())]
    return [
        Run(method, n_dims, n_features, combination)
        for n_dims, n_features, combination in itertools.product(dims, top_n, combinations)
    ]


def embed_grid(
    exp: Experiment,
    runs: Sequence[Run],
    chosen: Sequence[str],
    *,
    samples: Sequence[int] | None = None,
    ranking_k: int = 100,
    seed: int = 42,
    n_workers: int | None = None,
    values: str = "original",
) -> list[str]:
    """Rank the features once, compute the embedding of each run, and save the embeddings.

    Reads the `standard_adata_sub.h5ad` file. Ranks the features with `rank_features`, which
    raises `ValueError` for invalid ranking settings (`check_ranking`). With `combat`, reports the
    number of cells of `samples` without corrected values, when above 0. Orders the features of
    `chosen` by the ranking. `check_runs` then raises `ValueError` for a `top_n` out of range. Each
    run embeds the `top_n` best-ranked features of `chosen` with `embed`, in a spawned process
    (`parallel_map`).

    Each finished embedding is saved in `.obsm` under the run's embedding key, with the embedding's
    record in `.uns["embeddings"]`, in the layout given in the module's `Notes`. The inputs of an
    embedding are `chosen` in order, the samples with at least one embedded cell, `ranking_k`,
    `seed`, and `values`. An embedding saved under the key with the same inputs is replaced. A key
    in use in `.obsm` by an embedding with other inputs, or without a record, is given the suffix
    `_2`, `_3`, and so on: the first suffix that is free or held by an embedding with the same
    inputs.

    When at least one run finishes, the file is written and the keys saved are reported. The file
    is unchanged when no run finishes. `check_results` then raises `StepFailed` naming the failed
    runs by embedding key, or `Stopped` when the step is stopped before every run is submitted.

    Parameters
    ----------
    exp : Experiment
        The Experiment that holds the subsample file.
    runs : Sequence[Run]
        The runs to compute (e.g., from `make_runs`).
    chosen : Sequence[str]
        The chosen features: the features that define the neighbors of each cell in the ranking,
        and from which each run embeds the `top_n` best-ranked.
    samples : Sequence[int] | None, default=None
        The sample IDs of the cells ranked and embedded. None for every cell.
    ranking_k : int, default=100
        The number of neighbors of each cell in the ranking. Must be at least `MIN_RANKING_K` and
        below the number of cells ranked.
    seed : int, default=42
        The random seed of each embedding.
    n_workers : int | None, default=None
        The number of worker processes, capped at the number of runs. None for
        `fouri.parallel.worker_count`, with `EMBED_MEM_PER_WORKER` bytes of memory per worker.
    values : str, default="original"
        The values ranked and embedded: `original` for the z-scores in `.X`, or `combat` for the
        ComBat-corrected z-scores in the layer `COMBAT_LAYER`.

    Returns
    -------
    list[str]
        The embedding keys of the embeddings saved, in the order of `runs`.
    """
    path = adata_sub_path(exp)
    adata = ad.read_h5ad(path)
    ranking = rank_features(adata, chosen, samples=samples, k=ranking_k, values=values)
    if values == "combat":
        left_out = int((~_has_values(_values(adata, values)[_sample_mask(adata, samples)])).sum())
        if left_out:
            say(f"Left out, with no corrected values: {left_out:,} cells.")
    chosen_set = set(chosen)
    order = [feature for feature in ranking.index if feature in chosen_set]
    check_runs(runs, chosen)

    coordinates = parallel_map(
        function=functools.partial(_embed_job, path=path, samples=samples, seed=seed, values=values),
        items=[(run, order[: run.top_n]) for run in runs],
        desc="Embedding",
        unit="run",
        n_workers=n_workers,
        mem_per_worker=EMBED_MEM_PER_WORKER,
        names=[run_key(run) for run in runs],
    )

    sample_ids = adata.obs["sample_ID"].to_numpy()
    embeddings = adata.uns.setdefault("embeddings", {})
    keys = []
    for run, coords in zip(runs, coordinates, strict=True):
        if isinstance(coords, (Failed, Dropped)):
            continue
        features = order[: run.top_n]
        embedded = ~np.isnan(np.asarray(coords, dtype=np.float64)).any(axis=1)
        record = {
            "method": str(run.method),
            "dims": run.dims,
            "top_n": run.top_n,
            "settings": dict(run.settings),
            "chosen": list(chosen),
            "samples": sorted({int(sample) for sample in sample_ids[embedded]}),
            "ranking_k": ranking_k,
            "seed": seed,
            "values": values,
            "features": features,
            "scores": ranking[features].to_numpy(),
        }
        key = _free_key(adata, run_key(run), record)
        adata.obsm[key] = coords
        embeddings[key] = record
        keys.append(key)

    if keys:  # a file where every run failed is left as it was
        with written_whole(path) as partial:
            adata.write_h5ad(partial)
        say(
            f"Saved {len(keys)} embedding(s) to {path.name}, under these names in .obsm (the cell coordinates) "
            'and .uns["embeddings"] (the settings that made each):' + "".join(f"\n{key}" for key in keys) + "\n"
        )
    check_results(coordinates, unit="run")
    return keys


def run_key(run: Run) -> str:
    """Return the embedding key of a run, in the format given in the module's `Notes`."""
    # e.g. X_phate_3d_top10_decay40_gamma1_knn80_n_pca100_tauto; settings sorted by name, so a run
    # keeps its key
    parts = [f"X_{run.method.lower()}", f"{run.dims}d", f"top{run.top_n}"]
    parts += [f"{name}{value}" for name, value in sorted(run.settings.items())]
    return "_".join(parts)


def _embed_job(
    job: tuple[Run, list[str]], path: Path, samples: Sequence[int] | None, seed: int, values: str
) -> npt.NDArray[np.float64]:
    run, features = job
    return embed(
        path, run.method, features, samples=samples, dims=run.dims, settings=run.settings, seed=seed, values=values
    )


def _free_key(adata: ad.AnnData, key: str, record: Mapping[str, typing.Any]) -> str:
    embeddings = adata.uns.get("embeddings", {})
    candidate, number = key, 1
    while candidate in adata.obsm and not (candidate in embeddings and _same_inputs(embeddings[candidate], record)):
        number += 1
        candidate = f"{key}_{number}"
    return candidate


def _same_inputs(stored: Mapping[str, typing.Any], record: Mapping[str, typing.Any]) -> bool:
    return (
        [str(name) for name in stored["chosen"]] == list(record["chosen"])
        and [int(sample) for sample in stored["samples"]] == list(record["samples"])
        and int(stored["ranking_k"]) == record["ranking_k"]
        and int(stored["seed"]) == record["seed"]
        and str(stored.get("values", "original")) == record["values"]
    )
