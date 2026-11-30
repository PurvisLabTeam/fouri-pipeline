"""Reading of the embedding set-up saved in `experiment.json`, and the runs built from the set-up.

`saved_setup` reads the saved embedding set-up. `setup_runs` builds every run of a set-up.
`embedding_settings` builds the settings of the Embedding step (`fouri.run.make_embeddings`) from
the saved set-up.

Notes
-----
The embedding set-up is saved in `experiment.json` as a dict under `app.embedding`, written by the
set-up tab of the app's Embedding page. The set-up has the keys:

- `chosen`: the chosen features (`fouri.embedding`), as a list of column names of the cell table.
- `samples`: the sample IDs of the cells ranked and embedded, as a list of integers.
- `ranking_k`: the number of neighbors of each cell in the ranking, an integer.
- `top_n`: the numbers of best-ranked chosen features embedded, as a list of integers.
- `methods`: a dict keyed by each `fouri.embedding.Method` value, `PHATE` and `UMAP`. Each value is
  a dict with the keys `dims` and `settings`. `dims` is a list of the numbers of dimensions, as
  integers. No run of the method is made when `dims` is empty. `settings` is a dict of the values
  of each setting, as a list of numbers or text, keyed by the keyword argument of `phate.PHATE` or
  `umap.UMAP`. The settings are the keys of `SETTING_LABELS` for the method: `knn`, `t`, `gamma`,
  `decay`, and `n_pca` for PHATE, and `n_neighbors`, `min_dist`, and `metric` for UMAP.
- `skipped`: the embedding keys (`fouri.embedding.run_key`) of the runs not selected, as a list.
- `seed`: the random seed of each embedding, an integer.
- `values`: the values ranked and embedded, `original` or `combat` (`fouri.embedding.embed_grid`).

The runs of a set-up are the runs of every combination of a method's `dims`, `top_n`, and the
method's setting values (`fouri.embedding.make_runs`). A saved embedding set-up:

    {"chosen": ["R0_DNA_total_nuc_protein", "R1_CyclinA2_nuc_mean", "R2_CyclinB1_nuc_mean"],
     "samples": [1, 2], "ranking_k": 100, "top_n": [2, 3],
     "methods": {"PHATE": {"dims": [3], "settings": {"knn": [80], "t": ["auto"], "gamma": [1],
                                                     "decay": [40], "n_pca": [100]}},
                 "UMAP": {"dims": [], "settings": {"n_neighbors": [15], "min_dist": [0.1],
                                                   "metric": ["euclidean"]}}},
     "skipped": ["X_phate_3d_top3_decay40_gamma1_knn80_n_pca100_tauto"], "seed": 42,
     "values": "original"}
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast

import anndata as ad
import pandas as pd

from fouri import io
from fouri.config import Experiment
from fouri.embedding import Method, Run, make_runs, run_key

SETTING_LABELS: dict[Method, dict[str, str]] = {
    Method.PHATE: {
        "knn": "neighbors",
        "t": "diffusion time t",
        "gamma": "gamma",
        "decay": "decay",
        "n_pca": "PCA components",
    },
    Method.UMAP: {"n_neighbors": "neighbors", "min_dist": "smallest distance", "metric": "distance metric"},
}


def _whole(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _whole_list(value: object) -> bool:
    return isinstance(value, list) and all(_whole(item) for item in value)


def _text_list(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _value_list(value: object) -> bool:
    return isinstance(value, list) and all(
        isinstance(item, (int, float, str)) and not isinstance(item, bool) for item in value
    )


def _methods_problem(methods: object) -> str | None:
    if not isinstance(methods, dict):
        return '"methods" should be a set of methods.'
    for method, labels in SETTING_LABELS.items():
        if method.value not in methods:
            return f'"{method}" is missing from "methods".'
        spec = methods[method.value]
        if not isinstance(spec, dict):
            return f'"{method}" should be a set of settings.'
        if "dims" not in spec:
            return f'"dims" is missing from {method}.'
        if not _whole_list(spec["dims"]):
            return f'{method}\'s "dims" should be a list of whole numbers.'
        if "settings" not in spec:
            return f'"settings" is missing from {method}.'
        settings = spec["settings"]
        if not isinstance(settings, dict):
            return f'{method}\'s "settings" should be a set of settings.'
        for name in labels:
            if name not in settings:
                return f'{method}\'s setting "{name}" is missing.'
            if not _value_list(settings[name]):
                return f'{method}\'s "{name}" should be a list of values.'
    return None


_KEYS: dict[str, tuple[Callable[[Any], bool], str]] = {
    "chosen": (_text_list, "a list of feature names"),
    "samples": (_whole_list, "a list of whole numbers"),
    "ranking_k": (_whole, "a whole number"),
    "top_n": (_whole_list, "a list of whole numbers"),
    "methods": (lambda value: True, ""),
    "skipped": (_text_list, "a list of names"),
    "seed": (_whole, "a whole number"),
    "values": (lambda value: isinstance(value, str), "text"),
}


def _setup_problem(setup: object) -> str | None:
    if not isinstance(setup, dict):
        return "it is not a set of settings."
    for key, (fits, kind) in _KEYS.items():
        if key not in setup:
            return f'"{key}" is missing.'
        if key == "methods":
            problem = _methods_problem(setup[key])
            if problem is not None:
                return problem
        elif not fits(setup[key]):
            return f'"{key}" should be {kind}.'
    return None


def default_setup(chosen: Sequence[str], samples: Sequence[int]) -> dict[str, Any]:
    """Return the default embedding setup for the given features and samples.

    The default is a seed of 42 and run on uncorrected values, with ranking_k=100,
    top_n=min(10, number of samples), and PHATE 3D with knn=80, t=auto, decay=40, n_pca=100.
    """
    return {
        "chosen": list(chosen),
        "samples": list(samples),
        "ranking_k": 100,
        "top_n": [min(10, len(chosen))],
        "methods": {
            "PHATE": {
                "dims": [3],
                "settings": {"knn": [80], "t": ["auto"], "gamma": [1], "decay": [40], "n_pca": [100]},
            },
            "UMAP": {
                "dims": [],
                "settings": {"n_neighbors": [15], "min_dist": [0.1], "metric": ["euclidean"]},
            },
        },
        "skipped": [],
        "seed": 42,
        "values": "original",
    }


def saved_setup(exp: Experiment) -> dict[str, Any] | None:
    """Return the embedding set-up saved in the experiment's config, or None when none is saved.

    Parameters
    ----------
    exp : Experiment
        The Experiment that holds the saved set-up.

    Returns
    -------
    dict[str, Any] | None
        A deep copy of the set-up under `app.embedding` in `Experiment.config`, in the layout given
        in the module's `Notes`. None if `app` or `app.embedding` is missing or null.

    Raises
    ------
    ValueError
        If `app` is not a dict, or if the set-up is not a dict, does not have a key or setting given
        in the module's `Notes`, or has a value of a type other than the type given there. The
        message names the first key or setting found.

    Notes
    -----
    `experiment.json` is not read again. Keys and settings besides those of the module's `Notes`
    are not checked. The range of a number and the text of `values` are not checked.
    """
    app = exp.config.get("app")
    if app is None:
        return None
    if not isinstance(app, dict):
        raise ValueError('"app" in experiment.json is not a set of settings.')
    if app.get("embedding") is None:
        return None
    setup = app["embedding"]
    problem = _setup_problem(setup)
    if problem is not None:
        raise ValueError(problem)
    return cast(dict[str, Any] | None, copy.deepcopy(setup))


def setup_runs(setup: Mapping[str, Any]) -> list[Run]:
    """Return every run of a set-up's `top_n` and `methods`, the skipped runs included."""
    runs: list[Run] = []
    for method in Method:
        spec = setup["methods"][method.value]
        runs += make_runs(method, spec["dims"], setup["top_n"], spec["settings"])
    return runs


def embedding_settings(exp: Experiment) -> dict[str, Any] | None:
    """Return the Embedding step's settings from the saved set-up, or None when no set-up is saved.

    Reads the saved set-up with `saved_setup`, which raises `ValueError` for a set-up that cannot
    be read. When no set-up is saved, the set-up of `default_setup` is used on the features and
    samples of the cell table. The features are the columns of `.X` in the `standard_adata.h5ad`
    file (`fouri.io.adata_path`), in file order. The samples are the sample IDs of the included
    cells, sorted. An included cell with an empty `sample_ID` is left out of the samples. When
    `.obs` does not have an `included` column, every cell is counted as included. The runs are the
    runs of the set-up (`setup_runs`) whose embedding key is not in `skipped`.

    Parameters
    ----------
    exp : Experiment
        The Experiment that holds the saved set-up.

    Returns
    -------
    dict[str, Any] | None
        The settings of `fouri.run.make_embeddings`, as a dict with the keys `runs`, `chosen`,
        `samples`, `ranking_k`, `seed`, and `values`. `runs` is a list of dicts with `method`,
        `dims`, `top_n`, and `settings` keys, one per run not skipped (e.g., `{"method": "PHATE",
        "dims": 3, "top_n": 10, "settings": {"knn": 80, "t": "auto", ...}}`). `runs` is empty if
        every run is skipped. The other keys hold the set-up's values. None if no set-up is saved.
    """
    setup = saved_setup(exp)
    if setup is None:
        adata_path = io.adata_path(exp)
        if not adata_path.exists():
            return None
        adata = ad.read_h5ad(adata_path, backed="r")
        try:
            features = list(adata.var_names)
            included = adata.obs[adata.obs["included"]] if "included" in adata.obs.columns else adata.obs
        finally:
            adata.file.close()
        samples = sorted(int(s_id) for s_id in included[~pd.isna(included["sample_ID"])]["sample_ID"].unique())
        setup = default_setup(features, samples)
    skipped = set(setup["skipped"])
    runs = [run for run in setup_runs(setup) if run_key(run) not in skipped]
    return {
        "runs": [
            {"method": str(run.method), "dims": run.dims, "top_n": run.top_n, "settings": dict(run.settings)}
            for run in runs
        ],
        "chosen": list(setup["chosen"]),
        "samples": list(setup["samples"]),
        "ranking_k": setup["ranking_k"],
        "seed": setup["seed"],
        "values": setup["values"],
    }
