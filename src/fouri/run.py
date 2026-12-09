"""Command-line execution of a single pipeline step, recorded in the experiment's run record.

`main` runs the step named on the command line of `python -m fouri.run`. `run_step` runs a step in
the current process and appends the run to the run record. `command` builds the command line that
runs a step as a separate program. `check_settings` checks a step's settings against the parameters
of the step function. `build_cell_table` is the Build cell table step. `make_embeddings` is the
Embedding step. `reconvert` lists or reconverts the wells whose rounds changed in `info_exp.csv`.
`new_experiment` writes a new experiment's `experiment.json` and, when missing, `info_exp.csv`.
`print_status` reports the state of each step for each well and for the experiment. `manage_models`
lists or deletes the kept fine-tuned Cellpose models.

Notes
-----
The command line names a step (a `fouri.status.Step` value), `new`, `reconvert`, `status`, or
`models`. A step's settings are given as a JSON object (`--settings`) or as a YAML or JSON file
(`--settings-file`). Each `key=value` argument replaces one setting:

    python -m fouri.run measure --config experiment.json --wells B02 C02 \
        --settings '{"overwrite": true}' --progress measure.jsonl --run 20261109T173005
    python -m fouri.run measure --config experiment.json --settings-file measure.yaml ring_width=8
    python -m fouri.run reconvert --config experiment.json --wells B02 --dry-run
    python -m fouri.run new --config results --data nd2 --metadata well_metadata.csv
    python -m fouri.run status --config experiment.json --wells B02
    python -m fouri.run models --delete 20261117T204206

A step's name followed by `--help` prints the step's settings after the usual help.

The exit code is 0 for done, 1 for failed, 2 for a refused argument, and 3 for stopped. `reconvert`
also exits with 2 after listing the changed wells without `--dry-run` or `--force`. `status` exits
with 2 when the files cannot be read, and `models` with 1 when a deletion fails.

The run record (`fouri.io.run_record_path`) has one JSON object per line. `run_step` appends a
`started` line before the step function is called and an `ended` line after the step ends:

    {"run": "20261109T173005", "step": "measure", "settings": {"overwrite": true},
     "wells": ["B02"], "event": "started", "time": "2026-11-09T17:30:05", "pc": "IMAGING-PC",
     "user": "labuser", "fouri": {"version": "0.1.0", "commit": "164b457+changes"}}
    {..., "event": "ended", "time": "2026-11-09T17:31:12", ..., "seconds": 67.2,
     "outcome": "failed", "failed": ["B02"], "error": "1 well(s) failed: ..."}

- `run`: the id of the run the step belongs to (e.g., `20261109T173005`). Null if not given.
- `step`: the step's `Step` value.
- `settings`: the settings given. For Embedding without a `runs` setting, the settings of the
  saved embedding set-up, or of the default set-up when no set-up is saved, each replaced by the
  setting given of the same key.
- `wells`: the wells chosen for a step in `fouri.status.WELL_STEPS`. Null for any other step.
- `time`: the local time at which the line is written, to the second, in ISO 8601 format.
- `pc` and `user`: the PC's network name and the login name.
- `fouri`: the package version and git commit (`fouri_version`).
- `seconds`: the duration of the step in seconds.
- `outcome`: `done`, `failed`, or `stopped`.
- `failed`: the failed items listed by `fouri.report.StepFailed`. Empty otherwise.
- `error`: the error message (`fouri.parallel.error_in_words`). Empty unless the step failed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import getpass
import importlib.metadata
import inspect
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import pandas as pd
import yaml
from omegaconf import DictConfig, OmegaConf

from fouri import report
from fouri.adata import check_subsample
from fouri.config import CONFIG_NAME, Experiment, load_config, save_config
from fouri.experiment_setup import (
    SAMPLE_ID,
    conditions_in,
    fill_sample_ids,
    import_refusal,
    imported_rows,
    new_config,
    rounds_from_nd2,
)
from fouri.io import adata_path, adata_sub_path, run_record_path, write_info_file
from fouri.metadata import check_metadata, config_to_table, plate_sort_key, read_metadata_table, table_to_config
from fouri.models import delete_model, kept_models, shown_name
from fouri.parallel import error_in_words
from fouri.preprocess import changed_wells
from fouri.report import say
from fouri.status import (
    PER_WELL_STEPS,
    WELL_STEPS,
    State,
    Step,
    WellStatus,
    experiment_status,
    measured_wells,
    step_status,
)

STEP_NAMES = {
    Step.CONVERT: "Convert images",
    Step.SEGMENT: "Segment nuclei",
    Step.ALIGN: "Align rounds",
    Step.ARTIFACTS: "Find artifacts",
    Step.MEASURE: "Measure cells",
    Step.TABLE: "Build cell table",
    Step.BATCH: "Batch effects",
    Step.EMBEDDING: "Embedding",
    Step.EXPORT: "Export",
    Step.FINETUNE: "Fine-tune Cellpose",
}
EXIT_CODES = {"done": 0, "failed": 1, "stopped": 3}


def reconvert(config: str | Path, wells: Sequence[str] | None, *, dry_run: bool, force: bool) -> int:
    """List or reconvert the wells whose rounds changed in `info_exp.csv`.

    Finds the changed wells among `wells` with `fouri.preprocess.changed_wells`. With no changed
    well, reports so and returns 0, regardless of `dry_run` and `force`. With `force`, runs Convert
    images through `run_step` on the changed wells, with `reconvert_changed` true. The run is
    recorded in the run record. `force` takes precedence over `dry_run`. Without `force`, reports
    each changed well with the changed rounds and the outputs that exist, each output as
    `<directory>/<name>`. No file is deleted.

    The experiment is loaded without reporting the experiment's details. `fouri.config.load_config`
    raises `FileNotFoundError` for a missing `experiment.json` file. `changed_wells` raises
    `ValueError` for a well not in `well_list`.

    Parameters
    ----------
    config : str | Path
        The path to the `experiment.json` file or to the experiment directory holding it.
    wells : Sequence[str] | None
        The wells to check. None for every well in `well_list`.
    dry_run : bool
        If True, list the changed wells and return 0.
    force : bool
        If True, delete the outputs of the changed wells and convert the wells again.

    Returns
    -------
    int
        The exit code: 0 when no well is changed or with `dry_run`, the exit code of the outcome of
        Convert images (`EXIT_CODES`) with `force`, and 2 otherwise.
    """
    exp = load_config(Path(config), announce=False)
    changed = changed_wells(exp, wells)
    if changed == []:
        say("No well's rounds have changed in info_exp.csv.")
        return 0
    if force:
        outcome = run_step(
            Step.CONVERT, config, wells=[well.well for well in changed], settings={"reconvert_changed": True}
        )
        return EXIT_CODES[outcome]
    for well in changed:
        say(
            f"{well.well} ({', '.join(well.rounds)} changed): "
            f"{', '.join(f'{o.parent.name}/{o.name}' for o in well.outputs)}"
        )
    if dry_run:
        return 0

    say("Nothing deleted. Run again with --force to delete these and convert the well(s) again.")
    return 2


def _reason(error: Exception) -> str:
    if isinstance(error, OSError) and error.strerror:
        return f"{error.strerror}: {error.filename}" if error.filename else error.strerror
    return str(error).rstrip(".")


def _count(number: int, word: str) -> str:
    return f"{number} {word}{'' if number == 1 else 's'}"


def _with_metadata(config: dict[str, Any], source: str) -> dict[str, Any] | None:
    try:
        table = read_metadata_table(source)
    except (OSError, ValueError) as error:
        say(f"Can't import: {_reason(error)}")
        return None
    wells = config_to_table(config["well_list"], config["well_metadata"])
    columns = [str(column) for column in wells.columns if column not in ("well", SAMPLE_ID)]
    refusal = import_refusal(table, columns)
    if refusal is not None:
        say(refusal)
        return None
    columns += [str(column) for column in table.columns if column not in ("well", SAMPLE_ID, *columns)]
    records = [{str(key): value for key, value in row.items()} for row in wells.to_dict("records")]
    rows = imported_rows(records, {}, table, columns)
    rows.sort(key=lambda row: plate_sort_key(row["well"]))
    conditions = list(config["condition_columns"])
    filled = fill_sample_ids(
        pd.DataFrame(rows, columns=["well", SAMPLE_ID, *columns]), conditions, conditions_in(config, conditions)
    )
    issues = check_metadata(filled, conditions, config["well_list"])
    for _, message in issues:
        say(message)
    if any(level == "error" for level, _ in issues):
        return None
    well_list, well_metadata = table_to_config(filled)
    return {**config, "well_list": well_list, "well_metadata": well_metadata}


def new_experiment(config: str | Path, *, data: str = "", info_file: str = "", metadata: str | None = None) -> int:
    """Write a new experiment's `experiment.json` file and, when missing, its `info_exp.csv` file.

    The config is the one returned by `fouri.experiment_setup.new_config`. With `metadata`, the
    CSV's columns replace those of the wells the CSV lists, as Import CSV on the Experiment page
    replaces them (`fouri.experiment_setup.imported_rows`). Every other well keeps `sample_ID` 1.
    The sample IDs are then filled by `fouri.experiment_setup.fill_sample_ids`. The errors and
    warnings found by `fouri.metadata.check_metadata` are reported. When no file exists at the
    experiment's `info_exp.csv` path, the rounds returned by
    `fouri.experiment_setup.rounds_from_nd2` are written to the path (`fouri.io.write_info_file`).
    The results directory is created when missing.

    The exit code is 2, with no file written, for a refusal of `new_config`, a metadata CSV that
    cannot be read or is refused by `fouri.experiment_setup.import_refusal`, an error found by
    `check_metadata`, or an ND2 file that cannot be read. The exit code is also 2 when a write
    fails.

    Parameters
    ----------
    config : str | Path
        The path to the results directory or to the `experiment.json` file in it. The directory
        may not exist yet.
    data : str, default=""
        The ND2 directory, as typed in the New experiment dialog. An empty value gives the `data`
        directory in the results directory. A relative path is read against the results directory.
    info_file : str, default=""
        The `info_exp.csv` file, as typed in the New experiment dialog. An empty value gives
        `info_exp.csv` in the results directory. A relative path is read against the results
        directory.
    metadata : str | None, default=None
        The path to a well metadata CSV, read by `fouri.metadata.read_metadata_table`. None skips
        the metadata.

    Returns
    -------
    int
        The exit code: 0 when the files are written, 2 when refused.

    Notes
    -----
    No line is added to the run record.
    """
    path = Path(config).expanduser()
    folder = Path(os.path.abspath(path.parent if path.name == CONFIG_NAME else path))
    try:
        settings = new_config(folder, data=data, info_file=info_file)
    except ValueError as error:
        say(str(error))
        return 2
    if metadata is not None:
        with_metadata = _with_metadata(settings, metadata)
        if with_metadata is None:
            return 2
        settings = with_metadata
    config_path = folder / CONFIG_NAME
    exp = Experiment(settings, config_path)
    try:
        rounds = None if exp.info_file.exists() else rounds_from_nd2(exp.data_dir)
        folder.mkdir(parents=True, exist_ok=True)
        save_config(settings, config_path)
        if rounds is not None:
            write_info_file(exp, rounds)
    except (OSError, ValueError) as error:
        say(f"Not created: {_reason(error)}")
        return 2
    say(f"Wrote {config_path} with {_count(len(settings['well_list']), 'well')}.")
    if rounds is not None:
        say(
            f"Wrote {exp.info_file} with {_count(len(rounds), 'round')} from the ND2 files. "
            "Type the antibody in each channel, then run Convert images."
        )
    return 0


def _state_text(status: WellStatus) -> str:
    if status.state is State.PARTIAL:
        return f"{status.state.value} {status.done}/{status.total}"
    return status.state.value


def print_status(config: str | Path, wells: Sequence[str] | None = None) -> int:
    """Report the state of each chosen well in each per-well step and of each experiment-wide step.

    Loads the experiment from `config` without reporting the experiment's details. Reports the
    experiment key and the number of wells shown, then a table with a row per chosen well and a
    column per step in `fouri.status.PER_WELL_STEPS`. Each cell holds the state given by
    `fouri.status.step_status`, with the rounds done of the total for a `PARTIAL` state. The reason
    for each `BLOCKED` state is reported on a line under the table, then the state of Build cell
    table, Batch effects, and Embedding given by `fouri.status.experiment_status`, with the note
    when not empty. The experiment's directory name replaces an empty experiment key.

    An `OSError`, `ValueError`, or `KeyError` raised in reading the experiment, `info_exp.csv`, or
    an output file, or for a well not in `well_list`, is reported with the reason.

    Parameters
    ----------
    config : str | Path
        The path to the `experiment.json` file or to the experiment directory holding it.
    wells : Sequence[str] | None, default=None
        The wells to show. None for every well in `well_list`.

    Returns
    -------
    int
        The exit code: 0 when the status is reported, 2 when the files cannot be read.

    Notes
    -----
    No line is added to the run record.
    """
    try:
        exp = load_config(Path(config), announce=False)
        per_well = {step: step_status(exp, step, wells) for step in PER_WELL_STEPS}
        whole = experiment_status(exp)
    except (OSError, ValueError, KeyError) as error:
        say(f"Can't show the status: {_reason(error)}")
        return 2

    shown = list(per_well[PER_WELL_STEPS[0]])
    rows = [["Well", *(STEP_NAMES[step] for step in PER_WELL_STEPS)]]
    rows += [[well, *(_state_text(per_well[step][well]) for step in PER_WELL_STEPS)] for well in shown]
    widths = [max(len(row[column]) for row in rows) for column in range(len(rows[0]))]
    say(f"{exp.key or exp.config_path.parent.name}: {_count(len(shown), 'well')}")
    for row in rows:
        say("  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip())
    for well in shown:
        for step in PER_WELL_STEPS:
            status = per_well[step][well]
            if status.state is State.BLOCKED:
                say(f"{well}, {STEP_NAMES[step]}: {status.note}.")
    for step, output in whole.items():
        say(f"{STEP_NAMES[step]}: {output.state.value}" + (f", {output.note}" if output.note else ""))
    return 0


def manage_models(delete: str | None = None) -> int:
    """List the kept fine-tuned Cellpose models, or delete one kept model.

    Without `delete`, reports each readable kept model on a separate line, newest first
    (`fouri.models.kept_models`), as the display name (`fouri.models.shown_name`) followed by the
    directory name in brackets. Reports that no model is kept when no kept model is readable, then
    the directory names of the unreadable kept models when any exist.

    With `delete`, deletes the kept model through `fouri.models.delete_model`, without a
    confirmation. A name refused by `delete_model` is reported with the refusal. Any other `OSError`
    raised during the deletion is reported with the reason.

    Parameters
    ----------
    delete : str | None, default=None
        The directory name of the kept model to delete (e.g., `20261117T204206`). None lists the
        kept models.

    Returns
    -------
    int
        The exit code: 0 when the models are listed or the model is deleted, 2 for a name refused by
        `delete_model`, and 1 for a failed deletion.

    Notes
    -----
    No line is added to the run record.
    """
    if delete is not None:
        try:
            delete_model(delete)
        except FileNotFoundError as error:
            say(str(error))
            return 2
        except OSError as error:
            say(f"Not deleted: {_reason(error)}")
            return 1
        say(f"Deleted {delete}.")
        return 0

    models, skipped = kept_models()
    if not models:
        say("No fine-tuned model kept.")
    for model in models:
        say(f"{shown_name(model)} ({model.name})")
    if skipped:
        say(f"Not readable, left out: {', '.join(skipped)}")
    return 0


def build_cell_table(exp: Experiment, filters: Sequence[str] = (), labels: Sequence[str] = ()) -> None:
    """Build the cell table from the measured wells and write the table and the AnnData.

    Builds from the wells whose Measure cells state is `COMPLETE` (`fouri.status.measured_wells`).
    When a well in `well_list` is not measured, reports the number of wells built from and names the
    wells not measured. Joins the cell data file of each measured well with the well's metadata
    (`fouri.features.build_fullest_df`). Adds the derived features
    (`fouri.features.add_derived_features`). Removes the cells covered by an artifact mask
    (`fouri.artifacts.remove_covered`). The number of cells removed is reported, 0 included.

    Applies the saved filters named in `filters` to the cells left (`fouri.filters.named_filters`,
    `fouri.filters.apply_filters`). The result is added as the boolean column `included`. With
    filter names, reports the number of cells each filter leaves out and the number of cells kept.
    Without filter names, every cell is included. Adds a column for each saved label named in
    `labels` (`fouri.labels.named_labels`, `fouri.labels.apply_labels`), computed for every cell
    left, included or not. Reports the number of cells in each class of each label, and the number
    of cells in no class when above 0.

    `fouri.adata.build_adata` builds the AnnData and writes the `fullest_df.csv` and
    `standard_adata.h5ad` files. `named_filters`, `apply_filters`, `named_labels`, and
    `apply_labels` raise `ValueError` for a name not saved, a rule that cannot be applied, or a
    label named as a column of the table. Every refusal occurs before a file is written.

    Parameters
    ----------
    exp : Experiment
        The Experiment that holds the cell data files.
    filters : Sequence[str], default=()
        The names of the saved filters to apply (`fouri.filters.saved_filters`). Empty includes
        every cell.
    labels : Sequence[str], default=()
        The names of the saved labels to add, each a label's `column` (`fouri.labels.saved_labels`).
        Must not list a name multiple times.

    Raises
    ------
    ValueError
        If a label is listed multiple times in `labels`, a derived feature's name ends in
        `_covered`, a derived feature is named as a measured column, a metadata column, `sample_ID`,
        `well`, `label`, or `included` (`fouri.features.reserved_names`), no well is measured, or a
        cell data file for any well has unrecognized or missing columns. The checks run before the
        cell table is built.
    """
    given_counts = Counter(labels)
    duplicated_labels = sorted(label for label, count in given_counts.items() if count > 1)
    if duplicated_labels:
        raise ValueError(f"The following label(s) appear more than once: {', '.join(duplicated_labels)}.")

    from fouri.adata import build_adata
    from fouri.artifacts import remove_covered
    from fouri.features import add_derived_features, build_fullest_df, reserved_names, unrecognized_cell_data
    from fouri.filters import apply_filters, named_filters
    from fouri.labels import apply_labels, named_labels

    covered_names = [feature["name"] for feature in exp.derived_features if feature["name"].endswith("_covered")]
    if covered_names:
        raise ValueError(
            f"Invalid derived feature names found: {', '.join(covered_names)}. "
            "Please use derived feature names that do not end in '_covered' and that don't clash with existing ones."
        )
    reserved = reserved_names(exp)
    clashed_names = [feature["name"] for feature in exp.derived_features if feature["name"] in reserved]
    if clashed_names:
        raise ValueError(
            "\n".join(f"{name}: the cell table already has a column with this name." for name in clashed_names)
        )
    wells_measured, wells_unmeasured = measured_wells(exp)
    if not wells_measured:
        raise ValueError("Cannot build cell table; no well has been measured yet. Run measure cells first.")
    if wells_unmeasured:
        say(
            f"Building cell table from {len(wells_measured)} of {len(exp.well_list)} wells. "
            f"The following wells have not been measured yet: {', '.join(wells_unmeasured)}."
        )
    unrecognized = unrecognized_cell_data(exp, wells_measured)
    if unrecognized:
        raise ValueError(
            f"Unrecognized column format for the cell data tables of wells {', '.join(unrecognized)}. "
            "Run Measure cells on these wells with Overwrite."
        )

    table = add_derived_features(build_fullest_df(exp, wells_measured), exp.derived_features)
    initial_count = len(table)
    table, dropped_count = remove_covered(table)
    filter_rules = named_filters(exp, filters)
    report.say(f"Artifact masks removed {dropped_count:,} of {initial_count:,} cells.")

    included, filter_counts = apply_filters(table, filter_rules)
    table["included"] = included
    total_cells = len(table)
    if filters:
        for rule, count in filter_counts.items():
            report.say(f"{rule}: left out {count:,} cells of {total_cells:,}.")

        total_dropped = (~included).sum()
        report.say(
            f"Kept {(total_cells - total_dropped):,} of {total_cells:,} cells. "
            f"Filters dropped {total_dropped:,} cells."
        )
    if labels:
        label_rules = named_labels(exp, labels)
        applied_labels = apply_labels(table, label_rules)
        for label, col in applied_labels.items():
            table[label] = col
            label_counts = col.value_counts()
            no_group = col.isna().sum()
            message = f"'{label}': {', '.join(f'{group}: {count:,}' for group, count in label_counts.items())}."
            message = message if no_group == 0 else message + f" {no_group:,} cells are not in a class."
            report.say(message)

    build_adata(exp, table, labels)


def make_embeddings(
    exp: Experiment,
    runs: Sequence[Mapping[str, Any]],
    chosen: Sequence[str],
    *,
    samples: Sequence[int] | None = None,
    ranking_k: int = 100,
    seed: int = 42,
    values: str = "original",
    cells_per_sample: int = 2000,
    subsample_seed: int = 42,
    overwrite: bool = False,
    n_workers: int | None = None,
) -> list[str]:
    """Compute and save the embeddings of `runs` on the subsample of the cell table.

    Builds a `fouri.embedding.Run` from each entry of `runs`. A method that is not a
    `fouri.embedding.Method` value raises `ValueError`.

    With `overwrite`, or when the `standard_adata_sub.h5ad` file does not exist, draws a new
    subsample of the included cells in memory (`fouri.embedding.draw_subsample`), which raises
    `ValueError` for a cell table without an id or for a sample with no included cell. Otherwise
    reads the existing subsample and reports that the existing subsample is used.
    `fouri.adata.check_subsample` raises `ValueError` for a cell table without an id or for a
    subsample with a missing cell table id or drawn from a different cell table.

    `fouri.embedding.check_ranking` and `fouri.embedding.check_runs` then raise `ValueError` for a
    `values` that is not `original` or `combat`, a feature of `chosen` not in the subsample,
    `combat` values without the layer or without corrected cells in `samples`, `samples` without
    any cell, a `ranking_k` out of range, or a `top_n` outside 1 to the number of distinct features
    in `chosen`. A new subsample is written only after these checks pass
    (`fouri.embedding.write_subsample`). The new subsample replaces the subsample file and every
    embedding in the file.

    `fouri.embedding.embed_grid` ranks the features of `chosen` and computes each embedding in a
    spawned process. `embed_grid` saves the embeddings of the runs that finish to the subsample
    file, then raises `StepFailed` naming the failed runs, or `Stopped` when the step is stopped
    before every run is submitted.

    Parameters
    ----------
    exp : Experiment
        The Experiment that holds the cell table.
    runs : Sequence[Mapping[str, Any]]
        The embeddings to compute, as dicts with `method`, `dims`, and `top_n` keys and an optional
        `settings` key (e.g., `{"method": "PHATE", "dims": 3, "top_n": 10, "settings": {"knn":
        80}}`). `method` must be a `fouri.embedding.Method` value. `dims` must be 2 or 3. `settings`
        is passed to PHATE or UMAP.
    chosen : Sequence[str]
        The chosen features, whose values define the neighbors of each cell in the ranking. Each run
        embeds the `top_n` of these features with the lowest Laplacian scores.
    samples : Sequence[int] | None, default=None
        The sample IDs whose cells are ranked and embedded. None for every sample.
    ranking_k : int, default=100
        The number of neighbors of each cell in the ranking. Must be at least
        `fouri.embedding.MIN_RANKING_K` and below the number of cells ranked.
    seed : int, default=42
        The random seed for each embedding.
    values : str, default="original"
        The values ranked and embedded: `original` for `.X`, or `combat` for the ComBat-corrected
        values written by Batch effects (`fouri.io.COMBAT_LAYER`).
    cells_per_sample : int, default=2000
        The number of cells of each sample in a new subsample. Lowered to the smallest number of
        included cells in a sample.
    subsample_seed : int, default=42
        The random seed for a new subsample.
    overwrite : bool, default=False
        If True, draw a new subsample when the subsample file exists.
    n_workers : int | None, default=None
        The number of worker processes, capped at the number of runs. None for
        `fouri.parallel.worker_count`.

    Returns
    -------
    list[str]
        The keys in `.obsm` of the embeddings saved, in the order of `runs`.
    """
    import anndata as ad

    from fouri.embedding import Method, Run, check_ranking, check_runs, draw_subsample, embed_grid, write_subsample

    grid = [
        Run(Method(run["method"]), int(run["dims"]), int(run["top_n"]), dict(run.get("settings", {}))) for run in runs
    ]
    cut = overwrite or not adata_sub_path(exp).exists()
    if cut:
        subsampled = draw_subsample(exp, cells_per_sample=cells_per_sample, seed=subsample_seed)
    else:
        table_uns = ad.read_h5ad(adata_path(exp)).uns
        subsampled = ad.read_h5ad(adata_sub_path(exp))
        check_subsample(table_uns, subsampled.uns)
        report.say("Using the existing subsample. To subsample again, use overwrite=True")
    check_ranking(subsampled, chosen, samples, ranking_k, values)
    check_runs(grid, chosen)
    if cut:
        write_subsample(exp, subsampled)
    return embed_grid(
        exp, grid, chosen, samples=samples, ranking_k=ranking_k, seed=seed, n_workers=n_workers, values=values
    )


def step_function(step: Step) -> Callable[..., Any]:
    """Return the function that runs a step, called with the Experiment as the first argument."""
    if step is Step.CONVERT:
        from fouri.preprocess import preprocess

        return preprocess
    if step is Step.SEGMENT:
        from fouri.segment import segment_wells

        return segment_wells
    if step is Step.ALIGN:
        from fouri.align import find_transforms

        return find_transforms
    if step is Step.ARTIFACTS:
        from fouri.artifacts import find_artifacts

        return find_artifacts
    if step is Step.MEASURE:
        from fouri.measure import measure_wells

        return measure_wells
    if step is Step.BATCH:
        from fouri.batch import correct_batches

        return correct_batches
    if step is Step.EXPORT:
        from fouri.export import export_cells

        return export_cells
    if step is Step.FINETUNE:
        from fouri.finetune import finetune_cellpose

        return finetune_cellpose
    return build_cell_table if step is Step.TABLE else make_embeddings


def check_settings(step: Step, settings: Mapping[str, Any]) -> None:
    """Check a step's settings against the parameters of the step function.

    The step's settings are the parameters of the step function (`step_function`) after the first.
    A value's type must match the type of the parameter's default: a `bool` default accepts a
    `bool`, an `int` default an `int` other than a `bool`, a `float` default an `int` or a `float`
    other than a `bool`, a `str` default (a `StrEnum` member included) a `str`, and a `tuple`
    default a `tuple` or a `list`. A parameter defaulting to None or to a value of another type, or
    without a default, accepts any value.

    Parameters
    ----------
    step : Step
        The step.
    settings : Mapping[str, Any]
        The settings to check, keyed by parameter name (e.g., `{"overwrite": True}`).

    Raises
    ------
    ValueError
        If a setting is not a parameter of the step function, a parameter without a default is
        missing from `settings`, or a value's type does not match the type of the parameter's
        default. The checks run in that order. The message names the settings not accepted and
        lists the step's settings, names the missing settings, or names the setting, the type
        accepted, and the value given.
    """
    parameters = list(inspect.signature(step_function(step)).parameters.values())[1:]
    names = [p.name for p in parameters]
    unknown = sorted(set(settings) - set(names))
    if unknown:
        raise ValueError(
            f"{STEP_NAMES[step]} has no setting {', '.join(unknown)}. Its settings are: {', '.join(names) or 'none'}."
        )
    missing = [p.name for p in parameters if p.default is inspect.Parameter.empty and p.name not in settings]
    if missing:
        raise ValueError(f"{STEP_NAMES[step]} needs {', '.join(missing)}.")
    for param in parameters:
        if param.name not in settings:
            continue
        if param.default is inspect.Parameter.empty:
            continue

        setting = settings.get(param.name)

        should_raise = False
        kind_message = ""
        match param.default:
            case bool():
                should_raise = not isinstance(setting, bool)
                kind_message = "a boolean (true or false)"
            case int():
                should_raise = not isinstance(setting, int) or isinstance(setting, bool)
                kind_message = "an integer (a whole number)"
            case float():
                should_raise = not isinstance(setting, float | int) or isinstance(setting, bool)
                kind_message = "a number"
            case str():
                should_raise = not isinstance(setting, str)
                kind_message = "text"
            case tuple():
                should_raise = not isinstance(setting, tuple | list)
                kind_message = "a list"
            case _:
                continue
        if should_raise:
            message = (
                f"{STEP_NAMES[step]} takes the {param.name} setting as {kind_message}. Got {json.dumps(setting)}."
            )
            raise ValueError(message)


def command(
    step: Step | str,
    config: str | Path,
    *,
    wells: Sequence[str] | None = None,
    settings: Mapping[str, Any] | None = None,
    settings_file: str | Path | None = None,
    progress: str | Path | None = None,
    run: str | None = None,
) -> list[str]:
    """Return the command line that runs a step as a separate program, for `subprocess`.

    The command runs `python -m fouri.run` with the current Python interpreter (`sys.executable`).
    `--wells` is added when `wells` is not None, `--progress` when `progress` is not None, and
    `--run` when `run` is not None. With `settings_file`, `--settings-file` is added and `settings`
    is left out. Without `settings_file`, a non-empty `settings` is added as `--settings` in JSON.
    A `step` that is not a `Step` value raises `ValueError`.

    Parameters
    ----------
    step : Step | str
        The step, as a `Step` or a `Step` value (e.g., `measure`).
    config : str | Path
        The path to the `experiment.json` file or to the experiment directory holding it.
    wells : Sequence[str] | None, default=None
        The wells to process. None leaves out `--wells`.
    settings : Mapping[str, Any] | None, default=None
        The step's settings. Must be serializable as JSON.
    settings_file : str | Path | None, default=None
        The path to a YAML or JSON file of the step's settings.
    progress : str | Path | None, default=None
        The path to the progress file the step writes messages and bars to
        (`fouri.report.report_to`).
    run : str | None, default=None
        The id of the run the step belongs to, written to the run record.

    Returns
    -------
    list[str]
        The command line as a list of arguments, starting with `sys.executable`.
    """
    argv = [sys.executable, "-m", "fouri.run", Step(step).value, "--config", str(config)]
    if wells is not None:
        argv += ["--wells", *wells]
    if settings_file:
        settings_file = str(Path(settings_file))
        argv += ["--settings-file", settings_file]
    elif settings:
        argv += ["--settings", json.dumps(settings)]
    if progress is not None:
        argv += ["--progress", str(progress)]
    if run is not None:
        argv += ["--run", run]
    return argv


def fouri_version() -> dict[str, str | None]:
    """Return the installed version of the package and the git commit of the package's source.

    The version is the version of the installed `fouri-pipeline` distribution. The commit is the
    short hash of `HEAD` in the git repository holding the `fouri` package directory, with
    `+changes` appended when a tracked file differs from `HEAD`. Untracked files are not counted.
    When git is not installed, the directory is not in a git repository, or a git command takes
    more than 5 seconds, the commit is None.

    Returns
    -------
    dict[str, str | None]
        The version under `version` and the commit under `commit` (e.g., `{"version": "1.0.0",
        "commit": "164b457+changes"}`).
    """
    folder = Path(__file__).parent
    commit = None
    try:
        sha = subprocess.run(
            ["git", "-C", str(folder), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5
        )
        if sha.returncode == 0:
            dirty = subprocess.run(
                ["git", "-C", str(folder), "status", "--porcelain", "--untracked-files=no"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            commit = sha.stdout.strip() + ("+changes" if dirty.stdout.strip() else "")
    except (OSError, subprocess.SubprocessError):
        pass
    return {"version": importlib.metadata.version("fouri-pipeline"), "commit": commit}


def _record(exp: Experiment, entry: dict[str, Any]) -> None:
    with open(run_record_path(exp), "a", encoding="utf-8") as f:
        f.write(json.dumps(entry, default=str) + "\n")


def run_step(
    step: Step | str,
    config: str | Path,
    *,
    wells: Sequence[str] | None = None,
    settings: Mapping[str, Any] | None = None,
    run: str | None = None,
) -> Literal["done", "failed", "stopped"]:
    """Run a single step in the current process and record the run in the run record.

    Loads the experiment from `config` without reporting the experiment's details. For Embedding
    without a `runs` setting, the settings are those of the saved embedding set-up, or of the
    default set-up when no set-up is saved (`fouri.embedding_setup.embedding_settings`), each
    replaced by the setting in `settings` of the same key. A `runs` setting, an empty list
    included, is passed as given. Embedding without a `runs` setting fails when the saved set-up
    does not have any run selected, or when no set-up is saved and the cell table does not exist.

    For a step in `fouri.status.WELL_STEPS`, the `wells` setting passed to the step function is the
    wells chosen by `Experiment.choose_wells` from `wells`, else from the `wells` setting, else
    every well in `well_list`. Any other step fails when `wells` is not None. The settings are then
    checked with `check_settings`.

    Appends the `started` line to the run record, then calls the step function (`step_function`)
    with the Experiment and the settings as keyword arguments. The lines of the run record are
    described in the module's `Notes`. After the step ends, `fouri.report.finished` writes the
    outcome, the failed items, and the error to the progress file. The `ended` line is appended
    only when the `started` line was written.

    `fouri.report.Stopped` gives the outcome `stopped`. Any other `Exception` gives `failed`. The
    error message (`fouri.parallel.error_in_words`) and the failed items listed by
    `fouri.report.StepFailed` are recorded. The traceback is printed to standard error. A failure
    before the `started` line writes no line to the run record: a missing `experiment.json` file,
    a refused embedding set-up, a missing cell table with no set-up saved, a well not in
    `well_list`, or a refused setting. A `step` that is not a `Step` value raises `ValueError`
    before the experiment is loaded.

    Parameters
    ----------
    step : Step | str
        The step, as a `Step` or a `Step` value (e.g., `measure`).
    config : str | Path
        The path to the `experiment.json` file or to the experiment directory holding it.
    wells : Sequence[str] | None, default=None
        The wells for a step in `WELL_STEPS`. None for the `wells` setting, or for every well in
        `well_list` without a `wells` setting. Must be None for any other step.
    settings : Mapping[str, Any] | None, default=None
        The step's settings, passed to the step function as keyword arguments. None for no
        settings.
    run : str | None, default=None
        The id of the run the step belongs to, written to the run record (e.g., `20261109T173005`).

    Returns
    -------
    Literal["done", "failed", "stopped"]
        The outcome of the step.

    Notes
    -----
    `settings` itself is not modified. A `BaseException` that is not an `Exception` (e.g.,
    `KeyboardInterrupt`) is not caught: neither the `finished` line nor the `ended` line is written.
    """
    step = Step(step)
    settings = dict(settings or {})
    exp: Experiment | None = None
    entry: dict[str, Any] = {"run": run, "step": step.value, "settings": dict(settings)}  # wells go apart
    outcome: Literal["done", "failed", "stopped"] = "done"
    failed: list[str] = []
    error = ""
    started = time.monotonic()
    try:
        exp = load_config(config, announce=False)
        if step == Step.EMBEDDING and "runs" not in settings:
            from fouri.embedding_setup import embedding_settings

            embed_settings = embedding_settings(exp)
            if embed_settings is None:
                raise ValueError("No embedding setup is saved and there is no cell table. Run Build cell table first.")
            if embed_settings["runs"] == []:
                raise ValueError(
                    "No embedding is selected in the saved setup. Select embedding parameters in the Embedding page's "
                    "setup tab, or supply 'runs' and 'chosen' in the run settings."
                )

            settings = embed_settings | settings
            entry["settings"] = settings

        if step in WELL_STEPS:
            settings["wells"] = exp.choose_wells(wells if wells is not None else settings.get("wells"))
        elif wells is not None:
            raise ValueError(f"{STEP_NAMES[step]} always uses every well; it takes no wells.")
        entry["wells"] = settings.get("wells")
        check_settings(step, settings)
        entry.update(
            event="started", time=dt.datetime.now().isoformat(timespec="seconds"), pc=platform.node(),
            user=getpass.getuser(), fouri=fouri_version(),
        )  # fmt: skip
        _record(exp, entry)
        step_function(step)(exp, **settings)
    except report.Stopped:
        outcome = "stopped"
    except Exception as exception:  # any failure is reported to the app, then the program ends
        outcome = "failed"
        failed = [str(item) for item in getattr(exception, "failed", ())]  # StepFailed lists the failed items
        error = error_in_words(exception)
        traceback.print_exc()
    report.finished(outcome, failed=failed, error=error)
    if exp is not None and "event" in entry:
        ended = dt.datetime.now().isoformat(timespec="seconds")
        seconds = round(time.monotonic() - started, 1)
        _record(exp, {**entry, "event": "ended", "time": ended, "seconds": seconds, "outcome": outcome,
                      "failed": failed, "error": error})  # fmt: skip
    return outcome


def main(argv: Sequence[str] | None = None) -> int:
    """Run the step named on the command line of `python -m fouri.run` and return the exit code.

    With `new` as the first argument, parses `--config`, `--data`, `--info`, and `--metadata`, then
    returns the exit code of `new_experiment`. With `reconvert` as the first argument, parses
    `--config`, `--wells`, and at most one of `--dry-run` and `--force`, then returns the exit code
    of `reconvert`. With `status` as the first argument, parses `--config` and `--wells`, then
    returns the exit code of `print_status`. With `models` as the first argument, parses
    `--delete`, then returns the exit code of `manage_models`.

    Otherwise parses a step name (a `fouri.status.Step` value), `--config`, `--wells`, `--settings`
    (a JSON object), `--settings-file` (a YAML or JSON file), `--progress`, `--run`, and `key=value`
    overrides in any position. A `--wells` value holding `=` is an override. The settings are those
    of `--settings` or `--settings-file`. Each override replaces one setting with the value read as
    YAML (e.g., `ring_width=8`, `overwrite=true`, `wells=[B02, B09]`). With `--progress`, messages
    and bars are written to the progress file (`fouri.report.report_to`). The step runs through
    `run_step`. With `-h` or `--help` and a step name, the help ends with the step's settings
    (`fouri.step_settings.settings_help`).

    argparse exits with code 2 for an unknown step, an unknown option, a missing `--config`, or
    both `--dry-run` and `--force`.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        The arguments after `python -m fouri.run`. None for `sys.argv[1:]`.

    Returns
    -------
    int
        The exit code of `new_experiment`, `reconvert`, `print_status`, or `manage_models`, or the
        exit code of the step's outcome (`EXIT_CODES`).

    Raises
    ------
    SystemExit
        With code 2, after the usage and the message are printed, if an override does not contain
        `=` or starts with `=`, both `--settings` and `--settings-file` are given, `--settings` is
        not a JSON object, the settings file does not exist, cannot be read as YAML or JSON, or
        does not hold settings by name, or an override's value is not valid YAML.

    Notes
    -----
    A `--wells` given only `key=value` values passes an empty well list to `run_step`. The step
    then processes no well.
    """
    if argv is None:
        argv = sys.argv[1:]

    if argv and argv[0] == "new":
        new_parser = argparse.ArgumentParser(
            prog="python -m fouri.run new",
            description="Write experiment.json and, when missing, info_exp.csv from the ND2 files.",
        )
        new_parser.add_argument("--config", required=True, help="the results directory, or its experiment.json")
        new_parser.add_argument(
            "--data", default="", help="the ND2 directory; data in the results directory if left out"
        )
        new_parser.add_argument(
            "--info", default="", help="info_exp.csv; info_exp.csv in the results directory if left out"
        )
        new_parser.add_argument("--metadata", default=None, help="a well metadata CSV, read as Import CSV reads it")
        new_args = new_parser.parse_args(argv[1:])
        return new_experiment(new_args.config, data=new_args.data, info_file=new_args.info, metadata=new_args.metadata)

    if argv and argv[0] == "reconvert":
        reconvert_parser = argparse.ArgumentParser(
            prog="python -m fouri.run reconvert",
            description="List or reconvert the wells whose rounds changed in info_exp.csv.",
        )
        reconvert_parser.add_argument("--config", required=True, help="the experiment's experiment.json")
        reconvert_parser.add_argument("--wells", nargs="*", help="wells to check; every well if left out")
        group = reconvert_parser.add_mutually_exclusive_group()
        group.add_argument(
            "--dry-run",
            action="store_true",
            help="list the changed wells that would be deleted without deleting anything.",
        )
        group.add_argument(
            "--force", action="store_true", help="delete the changed wells' outputs and reconvert them."
        )
        reconvert_args = reconvert_parser.parse_args(argv[1:])
        return reconvert(
            reconvert_args.config, reconvert_args.wells, dry_run=reconvert_args.dry_run, force=reconvert_args.force
        )

    if argv and argv[0] == "status":
        status_parser = argparse.ArgumentParser(
            prog="python -m fouri.run status",
            description=(
                "Print each well's state in each step and the states of the experiment's outputs, "
                "as the Status page shows them."
            ),
        )
        status_parser.add_argument("--config", required=True, help="the experiment's experiment.json")
        status_parser.add_argument("--wells", nargs="*", help="wells to show; every well if left out")
        status_args = status_parser.parse_args(argv[1:])
        return print_status(status_args.config, status_args.wells)

    if argv and argv[0] == "models":
        models_parser = argparse.ArgumentParser(
            prog="python -m fouri.run models",
            description="List the kept fine-tuned Cellpose models, or delete one.",
        )
        models_parser.add_argument(
            "--delete", default=None, help="the directory name of the model to delete, in brackets in the list"
        )
        models_args = models_parser.parse_args(argv[1:])
        return manage_models(models_args.delete)

    epilog = None
    if "-h" in argv or "--help" in argv:
        named = next((arg for arg in argv if arg in {s.value for s in Step}), None)
        if named is not None:
            from fouri.step_settings import settings_help

            epilog = settings_help(Step(named))
    parser = argparse.ArgumentParser(
        prog="python -m fouri.run",
        description="Run one 4i pipeline step.",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("step", choices=[s.value for s in Step])
    parser.add_argument(
        "overrides",
        nargs="*",
        help="settings as key=value, which replace those from --settings or --settings-file",
    )
    parser.add_argument("--config", required=True, help="the experiment's experiment.json")
    parser.add_argument("--wells", nargs="*", help="wells to work on (per-well steps); every well if left out")
    parser.add_argument("--settings", default=None, help="the step's settings as a JSON object")
    parser.add_argument("--settings-file", default=None, help="the step's settings in a YAML or JSON file")
    parser.add_argument("--progress", help="write messages and bars to this file as JSON lines")
    parser.add_argument("--run", help="the run this step belongs to, written to the run record")
    args = parser.parse_intermixed_args(argv)

    if args.wells is not None:
        args.overrides.extend(well for well in args.wells if "=" in well)
        args.wells = [well for well in args.wells if "=" not in well]

    if args.overrides:
        invalid = [over for over in args.overrides if "=" not in over or over.startswith("=")]
        if invalid:
            raise parser.error(
                "\n".join(
                    f"Unrecognized override argument: {arg}. Write overrides as key=value, e.g., ring_width=8."
                    for arg in invalid
                )
            )

    settings: Any = {}
    if args.settings is not None and args.settings_file is not None:
        raise parser.error("Use either --settings or --settings-file, not both.")

    if args.settings is not None:
        try:
            settings = json.loads(args.settings)
        except json.JSONDecodeError as e:
            raise parser.error("--settings must be a JSON object, e.g. '{\"overwrite\": true}'") from e

    if args.settings_file is not None:
        settings_file = Path(args.settings_file)
        if not settings_file.exists():
            raise parser.error(f"No settings file found at {settings_file}")
        try:
            settings_loaded = OmegaConf.load(settings_file)
        except (yaml.YAMLError, OSError) as e:
            raise parser.error(f"Cannot read settings file at {settings_file} as YAML or JSON.") from e
        if not isinstance(settings_loaded, DictConfig):
            raise parser.error("--settings-file must hold settings by name, e.g. overwrite: true.")

        settings = OmegaConf.to_container(settings_loaded)

    if not isinstance(settings, dict):
        parser.error("--settings must be a JSON object, e.g. '{\"overwrite\": true}'")

    overrides = []
    for over in args.overrides:
        try:
            override = OmegaConf.from_dotlist([over])
        except yaml.YAMLError as e:
            raise parser.error(
                f"Unrecognized override argument: {over}. Write overrides as key=value, e.g., ring_width=8."
            ) from e
        overrides.append(override)

    settings = OmegaConf.to_container(OmegaConf.merge(settings, *overrides))
    report.report_to(args.progress)
    outcome = run_step(args.step, args.config, wells=args.wells, settings=settings, run=args.run)
    return EXIT_CODES[outcome]


if __name__ == "__main__":
    sys.exit(main())
