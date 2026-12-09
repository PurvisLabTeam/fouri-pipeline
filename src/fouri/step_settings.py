"""Documentation of each step's settings: the effect, the default, and the values taken.

`SETTING_DOCS` holds a `SettingDoc` for each parameter of each step function after the
Experiment (`fouri.run.step_function`). `settings_help` builds the lines that
`python -m fouri.run <step> --help` prints after the usual help. The Run page's tooltips are the
entries' effects, and `WORKERS_TOOLTIP` is the tooltip of Parallel processes. `main`,
run as `python -m fouri.step_settings`, writes `docs/reference/step-settings.md`; with `--check`,
reports a page that differs.

Notes
-----
The default and the values taken are read from the step function's signature, by the type rules
of `fouri.run.check_settings`: true or false for a `bool` default, a whole number for an `int`,
a number for a `float`, text for a `str` (a `StrEnum` member included), and a list for a
`tuple`. An empty tuple's default reads "none", and a parameter without a default reads
"required". `SettingDoc.default` and `SettingDoc.takes` replace these words when given. The
PHATE and UMAP settings inside Embedding's `runs` have no entry.
"""

from __future__ import annotations

import argparse
import inspect
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fouri.report import say
from fouri.run import STEP_NAMES, step_function
from fouri.status import Step

PAGE = Path(__file__).resolve().parents[2] / "docs" / "reference" / "step-settings.md"
PAGE_NAME = "docs/reference/step-settings.md"
STALE = f"{PAGE_NAME} differs from what python -m fouri.step_settings writes. Run it and commit the page."

CELLPOSE = "Cellpose's documentation"
CELLPOSE_DOCS = "https://cellpose.readthedocs.io/en/latest/"
PHATE = ("PHATE's documentation", "https://phate.readthedocs.io/en/stable/api.html#phate.phate.PHATE")
UMAP_PARAMETERS = ("UMAP's documentation", "https://umap-learn.readthedocs.io/en/latest/parameters.html")
UMAP_RANDOM_STATE = ("UMAP's documentation", "https://umap-learn.readthedocs.io/en/latest/api.html#umap.umap_.UMAP")
DELVE = ("DELVE's documentation", "https://github.com/jranek/delve#example-usage")
SKETCHKH = ("sketchKH's documentation", "https://github.com/jranek/SketchKH#example-usage")
AUTOMATIC = "Default Automatic, chosen from this PC's cores and free memory."
WORKERS_TOOLTIP = (
    "How many processes run in parallel: wells for Convert images and Measure cells, rounds for Align rounds. "
    "Automatic, the default, chooses the number from this PC's cores and free memory."
)


@dataclass(frozen=True)
class SettingDoc:
    """A step setting's documentation, shown on the settings page, in `--help`, and as a tooltip.

    Attributes
    ----------
    effect : str
        The effect on the data in one sentence, followed by the default (e.g., `Default 1.`). The
        tooltip of a Run page setting.
    see : tuple[tuple[str, str], ...], default=()
        The link text and address of each page of another package's documentation, for a setting
        passed to that package.
    default : str | None, default=None
        The default in words, replacing the default read from the signature. None for the default
        read from the signature.
    takes : str | None, default=None
        The values taken, in words, replacing the words read from the signature. None for the words
        read from the signature.
    """

    effect: str
    see: tuple[tuple[str, str], ...] = ()
    default: str | None = None
    takes: str | None = None


def _workers(effect: str) -> SettingDoc:
    return SettingDoc(f"{effect} {AUTOMATIC}", default="Automatic", takes="a whole number")


def _wells(effect: str) -> SettingDoc:
    return SettingDoc(f"{effect} Default every well.", default="every well", takes="a list of wells")


SETTING_DOCS: dict[Step, dict[str, SettingDoc]] = {
    Step.CONVERT: {
        "align_signal": SettingDoc(
            "Marks the channel holding this signal in each round as the alignment channel segmented by Segment "
            "nuclei; each round must have one alignment channel. Default DNA.",
        ),
        "n_workers": _workers("Processes this many wells in parallel."),
        "overwrite": SettingDoc(
            "Re-converts every chosen well and rewrites every round; a well whose rounds changed in "
            "info_exp.csv is still rejected. Default off.",
        ),
        "wells": _wells("Converts only these wells."),
        "reconvert_changed": SettingDoc(
            "Deletes every output of each chosen well whose rounds changed in info_exp.csv, manual edits included, "
            "and reconverts the well. Default off.",
        ),
    },
    Step.SEGMENT: {
        "diameter": SettingDoc(
            "Passed to Cellpose as diameter. Default 30.0.",
            ((CELLPOSE, CELLPOSE_DOCS + "settings.html#diameter"),),
        ),
        "flow_threshold": SettingDoc(
            "Passed to Cellpose as flow_threshold. Default 0.4.",
            ((CELLPOSE, CELLPOSE_DOCS + "settings.html#flow-threshold"),),
        ),
        "cellprob_threshold": SettingDoc(
            "Passed to Cellpose as cellprob_threshold. Default 0.0.",
            ((CELLPOSE, CELLPOSE_DOCS + "settings.html#cellprob-threshold"),),
        ),
        "min_size": SettingDoc(
            "Passed to Cellpose as min_size. Default 15.",
            ((CELLPOSE, CELLPOSE_DOCS + "api.html#cellpose.models.CellposeModel.eval"),),
        ),
        "model": SettingDoc(
            "Segments with Cellpose-SAM, built in, or with a fine-tuned model kept on this PC. Default Cellpose-SAM.",
            default="Cellpose-SAM",
            takes="a kept model's directory name",
        ),
        "allow_cpu": SettingDoc(
            "Segments on the CPU when this PC has no CUDA GPU, in place of refusing the step. Default off.",
        ),
        "overwrite": SettingDoc(
            "Segments every round of each chosen well again and replaces the round's labels; manually edited "
            "rounds are kept. Default off.",
        ),
        "wells": _wells("Segments only these wells."),
    },
    Step.ALIGN: {
        "downscale_factor": SettingDoc(
            "Shrinks the nucleus outlines by this factor before each round's transform is computed; 1 aligns at "
            "full size. Default 2.",
        ),
        "n_workers": _workers("Aligns this many rounds in parallel, across the chosen wells."),
        "overwrite": SettingDoc(
            "Aligns every round of each chosen well again and replaces the round's transform, manual alignments "
            "included. Default off.",
        ),
        "wells": _wells("Aligns only these wells."),
    },
    Step.ARTIFACTS: {
        "overwrite": SettingDoc(
            "Computes the artifact masks of every round of each chosen well again and replaces the round's masks; "
            "manually edited masks are kept. Default off.",
        ),
        "wells": _wells("Finds artifacts in these wells only."),
    },
    Step.MEASURE: {
        "ring_width": SettingDoc(
            "Sets how far each cytoplasmic ring reaches from the nucleus edge, in pixels; must be 1 or more. "
            "Default 6.",
        ),
        "ring_gap": SettingDoc(
            "Leaves a gap of this many pixels between each nucleus and every ring; must be 0 or more and below "
            "the ring width. Default 1.",
        ),
        "edge_margin": SettingDoc(
            "Excludes each cell whose nucleus or ring lies within this many pixels of the image edge or of a "
            "blank area of the montage; 0 excludes only cells touching one. Default 1.",
        ),
        "n_workers": _workers("Measures this many wells in parallel."),
        "overwrite": SettingDoc(
            "Measures every chosen well again and replaces its cell data. Default off.",
        ),
        "wells": _wells("Measures only these wells."),
    },
    Step.TABLE: {
        "filters": SettingDoc(
            "Marks as included the cells every saved filter of these names keeps; the other cells stay in the "
            "table, marked as excluded. Default none: every cell included.",
        ),
        "labels": SettingDoc(
            "Adds a column for each saved label of these names, giving each cell the class set by the label's "
            "rule. Default none.",
        ),
    },
    Step.BATCH: {
        "batch": SettingDoc(
            "Groups the cells into batches by this column, plate row or plate column, and removes the differences "
            "between batches with ComBat. Required.",
            default="required",
            takes="a column name, plate row or plate column",
        ),
        "keep": SettingDoc(
            "Keeps the differences between the conditions these columns define while ComBat removes those between "
            "batches; an empty list corrects every cell as one condition. Default every condition column with a "
            "value.",
            default="every condition column with a value",
            takes="a list of condition columns",
        ),
        "log_intensities": SettingDoc(
            "Corrects each channel's nucleus mean, ring mean and nucleus total on a log scale, ratios and shape as "
            "measured. Default on.",
        ),
    },
    Step.EMBEDDING: {
        "runs": SettingDoc(
            "Computes one embedding per run, each run naming the method (PHATE or UMAP), the dimensions (2 or 3), "
            "the number of top-ranked features and the method's own settings, passed to PHATE or UMAP. "
            "Default: the saved set-up's, or the default set-up's with none saved.",
            (PHATE, UMAP_PARAMETERS),
            default="the saved set-up's",
            takes="a list of runs",
        ),
        "chosen": SettingDoc(
            "Finds each cell's neighbors on these features to rank every feature by Laplacian score; each run "
            "embeds the top-ranked features among these. Default: the saved set-up's, every feature with none "
            "saved.",
            default="the saved set-up's",
            takes="a list of feature column names",
        ),
        "samples": SettingDoc(
            "Ranks and embeds only the cells of these samples. Default: the saved set-up's, every sample with none "
            "saved.",
            default="the saved set-up's",
            takes="a list of sample IDs",
        ),
        "ranking_k": SettingDoc(
            "Passed to DELVE as k; must be 4 or more and below the number of cells ranked. Default: the "
            "saved set-up's, 100 with none saved.",
            (DELVE,),
            default="the saved set-up's",
        ),
        "seed": SettingDoc(
            "Passed to PHATE and UMAP as random_state. Default: the saved set-up's, 42 with none saved.",
            (PHATE, UMAP_RANDOM_STATE),
            default="the saved set-up's",
        ),
        "values": SettingDoc(
            "Ranks and embeds the z-scores as built (original) or the ComBat-corrected z-scores written by Batch "
            "effects (combat). Default: the saved set-up's, original with none saved.",
            default="the saved set-up's",
        ),
        "cells_per_sample": SettingDoc(
            "Passed to sketchKH as num_subsamples, lowered first to the smallest sample's count of included "
            "cells. Default 2000.",
            (SKETCHKH,),
        ),
        "subsample_seed": SettingDoc(
            "Passed to sketchKH as frequency_seed. Default 42.",
            (SKETCHKH,),
        ),
        "overwrite": SettingDoc(
            "Draws a new subsample and replaces the subsample file with every embedding in it. Default off.",
        ),
        "n_workers": _workers("Computes this many embeddings in parallel."),
    },
    Step.EXPORT: {
        "name": SettingDoc(
            "Names the export file, written as exports/<name>.h5ad or exports/<name>.csv in the results "
            "directory. Required.",
            default="required",
            takes="text",
        ),
        "file_format": SettingDoc(
            "Writes an AnnData file (h5ad) or a CSV file (csv). Default h5ad.",
        ),
        "values": SettingDoc(
            "Writes the measurements (measured), the z-scores (zscores) or both (both). Default zscores.",
        ),
        "corrected": SettingDoc(
            "Writes the ComBat-corrected z-scores in place of the z-scores as built; refused with measurements "
            "alone. Default off.",
        ),
        "features": SettingDoc(
            "Writes only these features. Default every feature.",
            default="every feature",
            takes="a list of feature column names",
        ),
        "embeddings": SettingDoc(
            "Adds these embeddings of the subsample and limits the export to the subsampled cells still included. "
            "Default none.",
        ),
        "overwrite": SettingDoc(
            "Replaces an export file of the same name and format. Default off.",
        ),
    },
    Step.FINETUNE: {
        "n_epochs": SettingDoc(
            "Passed to Cellpose's training as n_epochs; must be 1 or more. Default 100.",
            ((CELLPOSE, CELLPOSE_DOCS + "api.html#cellpose.train.train_seg"),),
        ),
        "wells": _wells("Trains on the corrected regions of these wells only."),
    },
}


@dataclass(frozen=True)
class _Row:
    name: str
    default: str
    takes: str
    doc: SettingDoc | None


def _default_words(value: Any) -> str:
    if value is inspect.Parameter.empty:
        return "required"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, tuple) and not value:
        return "none"
    return str(value)


def _takes_words(value: Any) -> str:
    match value:
        case bool():
            return "true or false"
        case int():
            return "a whole number"
        case float():
            return "a number"
        case str():
            return "text"
        case tuple():
            return "a list"
        case _:
            return "any value"


def _rows(step: Step) -> list[_Row]:
    parameters = list(inspect.signature(step_function(step)).parameters.values())[1:]
    docs = SETTING_DOCS.get(step, {})
    rows = []
    for parameter in parameters:
        doc = docs.get(parameter.name)
        default = doc.default if doc is not None and doc.default is not None else _default_words(parameter.default)
        takes = doc.takes if doc is not None and doc.takes is not None else _takes_words(parameter.default)
        rows.append(_Row(parameter.name, default, takes, doc))
    return rows


def settings_help(step: Step) -> str:
    """Return the lines listing a step's settings, printed by `python -m fouri.run <step> --help`.

    The first line names the step. Each following line gives a parameter of the step function after
    the Experiment, in signature order: the name, the default, the values taken, the effect, and the
    link text and address of each page in `SettingDoc.see`, separated by two spaces. A parameter
    without an entry in `SETTING_DOCS` is listed without an effect or links.

    Parameters
    ----------
    step : Step
        The step.

    Returns
    -------
    str
        The lines, joined by newlines (e.g., `Measure cells settings:` followed by
        `edge_margin  default 1  a whole number  Excludes each cell …`).
    """
    lines = [f"{STEP_NAMES[step]} settings:"]
    for row in _rows(step):
        fields = [row.name, f"default {row.default}", row.takes]
        if row.doc is not None:
            fields += [row.doc.effect, *(f"{text}: {url}" for text, url in row.doc.see)]
        lines.append("  ".join(fields))
    return "\n".join(lines)


def _cell(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("|", "\\|")


def _missing() -> list[str]:
    missing = []
    for step in Step:
        function = step_function(step)
        missing += [
            f"{STEP_NAMES[step]} ({function.__name__}): {row.name} has no entry in SETTING_DOCS."
            for row in _rows(step)
            if row.doc is None
        ]
    return missing


def _page() -> str:
    lines = [
        "# Step settings",
        "",
        "The settings each step takes, at the command line and in the app.",
        "",
        "Generated from the code by `uv run python -m fouri.step_settings`; not edited manually.",
    ]
    for step in Step:
        lines += ["", f"## {STEP_NAMES[step]} (`{step.value}`)", "", "| Setting | Default | Takes | Effect |"]
        lines.append("|---|---|---|---|")
        for row in _rows(step):
            doc = row.doc if row.doc is not None else SettingDoc("")
            links = "".join(f" [{_cell(text)}]({url})" for text, url in doc.see)
            lines.append(f"| `{row.name}` | {_cell(row.default)} | {_cell(row.takes)} | {_cell(doc.effect)}{links} |")
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Write the step settings page, or check the page, and return the exit code.

    Writes `docs/reference/step-settings.md` from the step functions' signatures and `SETTING_DOCS`:
    a section per step in run order, each with a table of the step's settings (name, default, values
    taken, effect, and links). A parameter without an entry in `SETTING_DOCS` is reported by name,
    and no file is written. With `--check`, compares the page with the text that would be written,
    and reports a page that differs or is missing. No file is written.

    Parameters
    ----------
    argv : Sequence[str] | None, default=None
        The arguments after `python -m fouri.step_settings`. None for `sys.argv[1:]`.

    Returns
    -------
    int
        The exit code: 0 when the page is written or matches, 1 when a parameter has no entry or,
        with `--check`, when the page differs.
    """
    parser = argparse.ArgumentParser(
        prog="python -m fouri.step_settings",
        description=f"Write {PAGE_NAME} from the step functions' signatures and SETTING_DOCS.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit 1, writing no file, when the page differs from what would be written",
    )
    args = parser.parse_args(argv)

    missing = _missing()
    for line in missing:
        say(line)
    if missing:
        return 1
    page = _page()
    if args.check:
        written = PAGE.read_text(encoding="utf-8") if PAGE.exists() else None
        if written != page:
            say(STALE)
            return 1
        return 0
    PAGE.parent.mkdir(parents=True, exist_ok=True)
    PAGE.write_text(page, encoding="utf-8", newline="\n")
    say(f"Wrote {PAGE_NAME}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
