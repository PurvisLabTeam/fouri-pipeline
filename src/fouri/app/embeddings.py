"""Setting checks, run time estimates, sample names, and embedding records for the Embedding page.

`read_values` and `read_number` read the values typed in a setting box, checked by the setting's
`Rule` in `RULES`. `run_seconds`, `total_seconds`, `runs_at_once`, and `time_text` estimate the run
time of a set-up. `save_setup` saves the embedding set-up (`fouri.embedding_setup`). `sample_number`
reads a sample ID. `sample_names` names each sample. `subsample_is_current`, `embedding_keys`,
`embedding_names`, and `record_rows` describe the subsample and the embeddings of the subsample
(`fouri.embedding`).
"""

from __future__ import annotations

import contextlib
import copy
import io
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import anndata as ad
import h5py
import pandas as pd
from anndata.io import read_elem

from fouri.adata import is_current_subsample
from fouri.app.cells import CONDITION_JOIN
from fouri.app.state import save_app_value
from fouri.config import Experiment
from fouri.embedding import EMBED_MEM_PER_WORKER, MIN_RANKING_K, Method, Run
from fouri.embedding_setup import _whole
from fouri.io import adata_path
from fouri.metadata import natural_key, plate_sort_key
from fouri.parallel import worker_count

RECORDS = "embeddings"
SUBSAMPLE = "subsample"
ORIGINAL, COMBAT = "original", "combat"
VALUES_NAMES = {ORIGINAL: "Original", COMBAT: "ComBat-corrected"}

SECONDS_PER_RUN = {(Method.PHATE, 2): 9.0, (Method.PHATE, 3): 9.0, (Method.UMAP, 2): 15.0, (Method.UMAP, 3): 20.0}
CELLS_TIMED = 8000
METRICS = ("euclidean", "manhattan", "cosine", "correlation")


def _number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass(frozen=True)
class Rule:
    """Values accepted for an embedding setting, with the descriptions used in refusal messages."""

    one: str
    many: str
    accepts: Callable[[Any], bool]


_WHOLE_1 = Rule("a whole number, 1 or more", "whole numbers, 1 or more", lambda v: _whole(v) and v >= 1)
RULES: dict[str, Rule] = {
    "top_n": _WHOLE_1,
    "ranking_k": Rule(
        f"a whole number, {MIN_RANKING_K} or more",
        f"whole numbers, {MIN_RANKING_K} or more",
        lambda v: _whole(v) and v >= MIN_RANKING_K,
    ),
    "seed": Rule("a whole number, 0 or more", "whole numbers, 0 or more", lambda v: _whole(v) and v >= 0),
    "knn": _WHOLE_1,
    "n_pca": _WHOLE_1,
    "n_neighbors": Rule("a whole number, 2 or more", "whole numbers, 2 or more", lambda v: _whole(v) and v >= 2),
    "t": Rule(
        "a whole number, 1 or more, or auto",
        "whole numbers, 1 or more, or auto",
        lambda v: v == "auto" or (_whole(v) and v >= 1),
    ),
    "gamma": Rule("a number from -1 to 1", "numbers from -1 to 1", lambda v: _number(v) and -1 <= v <= 1),
    "decay": Rule("a number above 0", "numbers above 0", lambda v: _number(v) and v > 0),
    "min_dist": Rule("a number, 0 or more", "numbers, 0 or more", lambda v: _number(v) and v >= 0),
    "metric": Rule(
        "euclidean, manhattan, cosine or correlation",
        "euclidean, manhattan, cosine or correlation",
        lambda v: v in METRICS,
    ),
}


def _value(text: str) -> int | float | str:
    text = text.strip()
    try:
        return int(text)
    except ValueError:
        pass
    try:
        number = float(text)
    except ValueError:
        return text.lower()
    if not math.isfinite(number):
        return text.lower()
    return int(number) if number.is_integer() else number


def read_values(text: str, name: str) -> tuple[list[Any], str | None]:
    """Read the comma-separated values of a setting box, deduplicated, and the refusal or None."""
    values: list[Any] = []
    wrong = False
    for item in str(text).split(","):
        if not item.strip():
            continue
        value = _value(item)
        if not RULES[name].accepts(value):
            wrong = True
        elif value not in values:
            values.append(value)
    if wrong:
        return values, f"enter {RULES[name].many}."
    if not values:
        return values, "enter at least one value."
    return values, None


def read_number(value: float | None, name: str) -> tuple[int | None, str | None]:
    """Read a number box's value as an integer setting, and the refusal or None."""
    if value is None:
        return None, "enter a value."
    number = int(value) if float(value).is_integer() else value
    if not RULES[name].accepts(number):
        return None, f"enter {RULES[name].one}."
    return int(number), None


def run_seconds(run: Run, cells: int) -> float:
    """Scale the `SECONDS_PER_RUN` time of a run from `CELLS_TIMED` cells to `cells` cells."""
    return SECONDS_PER_RUN[run.method, run.dims] * cells / CELLS_TIMED


def total_seconds(seconds: Sequence[float], at_once: int) -> float:
    """Return the seconds of runs processed `at_once` in parallel, longest-processing-time first."""
    lanes = [0.0] * max(at_once, 1)
    for one in sorted(seconds, reverse=True):
        lanes[lanes.index(min(lanes))] += one
    return max(lanes)


def runs_at_once(count: int) -> int:
    """Return the number of embedding runs processed in parallel on this PC, without printing."""
    with contextlib.redirect_stdout(io.StringIO()):
        return int(worker_count(max_count=count, mem_per_worker=EMBED_MEM_PER_WORKER, unit="run"))


def time_text(seconds: float) -> str:
    """Return a duration in seconds as text, at least 1 s (e.g., `1 h 5 min`, `2 min 30 s`)."""
    whole = max(round(seconds), 1)
    hours, rest = divmod(whole, 3600)
    minutes, rest = divmod(rest, 60)
    if hours:
        return f"{hours} h {minutes} min" if minutes else f"{hours} h"
    if minutes:
        return f"{minutes} min {rest} s" if rest else f"{minutes} min"
    return f"{rest} s"


def save_setup(exp: Experiment, setup: Mapping[str, Any]) -> Experiment:
    """Save a set-up under `app.embedding`, raising `ValueError` if `app` is not a dict."""
    return save_app_value(exp, "embedding", copy.deepcopy(dict(setup)))


def _blank(value: object) -> bool:
    return value is None or (isinstance(value, float) and math.isnan(value)) or not str(value).strip()


def sample_number(text: str) -> int | None:
    """Return a sample ID read from text as an integer, or None when not an integer."""
    try:
        number = float(text)
    except ValueError:
        return None
    return int(number) if number.is_integer() else None


def sample_names(cells: pd.DataFrame, exp: Experiment) -> dict[int, str]:
    """Name each sample ID by the ID and the condition of the ID's first well in plate order."""
    if "sample_ID" not in cells or "well" not in cells:
        return {}
    pairs = cells[["sample_ID", "well"]].astype(str).drop_duplicates()
    first: dict[int, str] = {}
    for text, well in sorted(zip(pairs["sample_ID"], pairs["well"], strict=True), key=lambda p: plate_sort_key(p[1])):
        sample = sample_number(text)
        if sample is not None:
            first.setdefault(sample, well)
    metadata = exp.well_metadata
    wells = set(pairs["well"])
    columns = [c for c in exp.condition_columns if any(not _blank(metadata.get(w, {}).get(c)) for w in wells)]
    names: dict[int, str] = {}
    for sample in sorted(first):
        meta = metadata.get(first[sample], {})
        condition = CONDITION_JOIN.join(str(meta[c]).strip() for c in columns if not _blank(meta.get(c)))
        names[sample] = f"{sample}: {condition}" if condition else str(sample)
    return names


def subsample_is_current(exp: Experiment, subsample: ad.AnnData) -> bool:
    """Return whether a subsample was drawn from the current cell table, False when absent."""
    table_uns: dict[str, Any] = {}
    path = adata_path(exp)
    if path.is_file():
        with h5py.File(path, "r") as file:
            if "uns/cell_table" in file:
                table_uns["cell_table"] = read_elem(file["uns/cell_table"])
    return is_current_subsample(table_uns, subsample.uns)


def embedding_keys(adata: ad.AnnData) -> list[str]:
    """List the `.obsm` keys with a record in `.uns["embeddings"]`, in natural order."""
    records = adata.uns.get(RECORDS, {})
    return sorted((key for key in adata.obsm if key in records), key=natural_key)


def _name(record: Mapping[str, Any]) -> str:
    parts = [f"{record['method']} {int(record['dims'])}D", f"top {int(record['top_n'])} features"]
    parts += [f"{name} {value}" for name, value in sorted(dict(record.get("settings", {})).items())]
    return " · ".join(parts)


def embedding_names(adata: ad.AnnData) -> dict[str, str]:
    """Return a display name for each embedding key, numbering a repeated name (e.g., `(2)`)."""
    names: dict[str, str] = {}
    seen: dict[str, int] = {}
    for key in embedding_keys(adata):
        name = _name(adata.uns[RECORDS][key])
        seen[name] = seen.get(name, 0) + 1
        names[key] = name if seen[name] == 1 else f"{name} ({seen[name]})"
    return names


def _joined(values: Iterable[Any]) -> str:
    return "\n".join(str(value) for value in values)


def _titled(column: str, titles: Mapping[str, str]) -> str:
    title = titles.get(column, column)
    return column if title == column else f"{title} ({column})"


def record_rows(adata: ad.AnnData, key: str, titles: Mapping[str, str]) -> list[tuple[str, str | list[str]]]:
    """Return an embedding's record as (label, value) rows for the Embedding page's view tab.

    The value of `Chosen features` and of `Features used` is a list of lines, one per feature: the
    feature's title followed by the column name in brackets, or the column name alone when the title
    is the column name. Each line of `Features used` ends with the feature's score. Every other
    value is text.

    Parameters
    ----------
    adata : ad.AnnData
        The subsample holding the embedding.
    key : str
        The embedding's key in `.obsm`.
    titles : Mapping[str, str]
        The title of each column (e.g., `AKT · nucleus mean` for `R8_AKT_nuc_mean`), as given by
        `fouri.app.names.Feature.title`.

    Returns
    -------
    list[tuple[str, str | list[str]]]
        The rows, in display order.
    """
    record = adata.uns[RECORDS][key]
    rows: list[tuple[str, str | list[str]]] = [
        ("Method", str(record["method"])),
        ("Dimensions", str(int(record["dims"]))),
        ("Top N", str(int(record["top_n"]))),
    ]
    rows += [(str(name), str(value)) for name, value in sorted(dict(record.get("settings", {})).items())]
    used = zip(record["features"], record["scores"], strict=True)
    rows += [
        ("Chosen features", [_titled(str(column), titles) for column in record["chosen"]]),
        ("Samples", _joined(int(sample) for sample in record["samples"])),
        ("Values", VALUES_NAMES.get(str(record["values"]), str(record["values"]))),
        ("Ranking k", str(int(record["ranking_k"]))),
        ("Seed", str(int(record["seed"]))),
        ("Subsample seed", str(int(adata.uns[SUBSAMPLE]["seed"]))),
        ("Features used", [f"{_titled(str(feature), titles)} {float(score):.3f}" for feature, score in used]),
    ]
    return rows
