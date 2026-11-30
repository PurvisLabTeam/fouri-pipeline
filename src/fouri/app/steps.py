"""The pipeline steps as offered on the Run page, with the settings shown on each step card.

`SETTINGS` lists the settings each step card can show. `DESCRIPTIONS` holds the line describing each
step. `shown_settings` selects the settings taken by the step's function. `default` reads a
setting's default from the signature of the step's function. `settings_for` builds the settings
sent to the step's subprocess. Each step's function is looked up through `fouri.run.step_function`
and not called. `changed_well_line` describes a changed well for the Run page's question before
Convert images converts the well again.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from fouri.config import Experiment
from fouri.io import cell_data_path, round_table_path, tmat_path
from fouri.models import kept_models, shown_name
from fouri.run import step_function
from fouri.status import PER_WELL_STEPS, Step

if TYPE_CHECKING:
    from fouri.preprocess import ChangedWell

BUILT_IN_MODEL = "Cellpose-SAM (built in)"


@dataclass(frozen=True)
class Setting:
    """A step setting shown on a step card, with the setting's label and the kind of control."""

    name: str
    label: str
    control: Literal["text", "number", "choice", "switch"]
    choices: Callable[[], dict[Any, str]] | None = None


def model_choices() -> dict[Any, str]:
    """Return Segment nuclei's `model` choices: Cellpose-SAM (None), then each kept model."""
    models, _ = kept_models()
    return {None: BUILT_IN_MODEL} | {model.name: shown_name(model) for model in models}


def models_left_out() -> str | None:
    """Return the line naming the unreadable kept models, or None when every model is readable."""
    _, skipped = kept_models()
    return f"Left out, model.json can't be read: {', '.join(skipped)}." if skipped else None


SETTINGS: dict[Step, list[Setting]] = {
    Step.CONVERT: [Setting("align_signal", "Alignment signal", "text")],
    Step.SEGMENT: [
        Setting("diameter", "Cell diameter", "number"),
        Setting("flow_threshold", "Flow threshold", "number"),
        Setting("cellprob_threshold", "Cell probability threshold", "number"),
        Setting("min_size", "Smallest nucleus kept (px)", "number"),
        Setting("model", "Model", "choice", model_choices),
    ],
    Step.ALIGN: [Setting("downscale_factor", "Downscale factor", "number")],
    Step.ARTIFACTS: [],
    Step.MEASURE: [
        Setting("ring_width", "Ring width", "number"),
        Setting("ring_gap", "Ring gap", "number"),
        Setting("edge_margin", "Edge margin (px)", "number"),
    ],
    Step.TABLE: [],
    Step.BATCH: [],
    Step.EMBEDDING: [
        Setting("cells_per_sample", "Cells per sample", "number"),
        Setting("subsample_seed", "Subsample seed", "number"),
    ],
}

DESCRIPTIONS = {
    Step.CONVERT: "Read the ND2 files and save every channel as a TIFF",
    Step.SEGMENT: "Outline every nucleus with Cellpose",
    Step.ALIGN: "Align every round to the anchor round",
    Step.ARTIFACTS: "Mask artifacts in every channel; for now every mask is empty",
    Step.MEASURE: "Measure every cell in every channel; exclude cells touching an image edge or a blank area",
    Step.TABLE: "Combine the wells, add derived features, filters and labels, save the AnnData",
    Step.BATCH: "Measure batch effects within conditions and correct them with ComBat",
    Step.EMBEDDING: "Subsample each sample and compute the embeddings set up on the Embedding page",
}

# the steps whose n_workers counts wells: Segment nuclei has no pool, and Embedding's counts runs
WELL_WORKER_STEPS = (Step.CONVERT, Step.ALIGN, Step.MEASURE)

RUN_PAGE_STEPS: tuple[Step, ...] = tuple(step for step in Step if step not in (Step.EXPORT, Step.FINETUNE))
OVERWRITE_STEPS: tuple[Step, ...] = (*PER_WELL_STEPS, Step.EMBEDDING)


def _parameters(step: Step) -> dict[str, inspect.Parameter]:
    """Return the step function's parameters after the experiment."""
    parameters = list(inspect.signature(step_function(step)).parameters.values())[1:]
    return {parameter.name: parameter for parameter in parameters}


def shown_settings(step: Step) -> list[Setting]:
    """Return the step's rows of `SETTINGS` that name a parameter of the step's function."""
    parameters = _parameters(step)
    return [setting for setting in SETTINGS[step] if setting.name in parameters]


def default(step: Step, name: str) -> Any:
    """Return a setting's default value, read from the signature of the step's function."""
    return _parameters(step)[name].default


def whole_number(step: Step, name: str) -> bool:
    """Return whether a setting takes integers: an int default and no `float` in the annotation."""
    parameter = _parameters(step)[name]
    value = parameter.default
    return isinstance(value, int) and not isinstance(value, bool) and "float" not in str(parameter.annotation)


def can_tick(step: Step) -> bool:
    """Return whether every parameter of the step's function after the Experiment has a default."""
    return all(parameter.default is not inspect.Parameter.empty for parameter in _parameters(step).values())


def _as_set(step: Step, name: str, value: Any) -> Any:
    """Return a box's value as the step takes it: a whole number as an int, 8 rather than 8.0."""
    if isinstance(value, float) and value.is_integer() and whole_number(step, name):
        return int(value)
    return value


def settings_for(step: Step, shown: Mapping[str, Any], *, overwrite: bool, workers: int | None) -> dict[str, Any]:
    """Return the settings sent to the step's subprocess, without blank or default shown values."""
    parameters = _parameters(step)
    settings: dict[str, Any] = {}
    if step in OVERWRITE_STEPS and "overwrite" in parameters:
        settings["overwrite"] = overwrite
    if workers is not None and step in WELL_WORKER_STEPS and "n_workers" in parameters:
        settings["n_workers"] = workers
    for setting in shown_settings(step):
        value = shown.get(setting.name)
        if value is None or (isinstance(value, str) and not value.strip()):  # an empty box keeps the default
            continue
        value = _as_set(step, setting.name, value.strip() if isinstance(value, str) else value)
        if value != parameters[setting.name].default:
            settings[setting.name] = value
    return settings


def _output_names(exp: Experiment, well: str) -> dict[Path, str]:
    return {
        round_table_path(exp, well): "round table",
        Path(exp.output_images) / well: "images",
        Path(exp.segmented) / well: "labels",
        tmat_path(exp, well, ".npy"): "transforms",
        Path(exp.masks) / well: "masks",
        cell_data_path(exp, well): "cell data",
    }


def changed_well_line(exp: Experiment, changed: ChangedWell) -> str:
    """Return the line for a `ChangedWell`: changed rounds, outputs, and hand-edited rounds."""
    names = _output_names(exp, changed.well)
    outputs = ", ".join(names.get(path, path.name) for path in changed.outputs)
    line = f"{changed.well} ({', '.join(changed.rounds)} changed): {outputs}."
    if changed.hand_edited:
        line += f" Hand-edited: {', '.join(changed.hand_edited)}."
    return line
