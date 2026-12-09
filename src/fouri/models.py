"""Kept fine-tuned Cellpose models: listing, lookup by name, display names, and deletion.

`kept_models` lists the kept models. `model_path` returns the model file of a kept model by name.
`shown_name` returns the display name of a kept model. `models_dir` returns the directory of the
kept models. `delete_model` deletes a kept model.

Notes
-----
`fouri.finetune` writes the kept models. The layout of a kept model's directory and of the
`model.json` file is in the module `Notes` of `fouri.finetune`. A kept model is readable when the
`model.json` file is valid JSON with every key of that layout. Each value must have the type
`fouri.finetune` writes: `created` a string read by `datetime.fromisoformat`, `experiment_key` and
`config` strings, `squares` and `n_epochs` integers, and `wells` a dict of lists of integers keyed
by strings. A boolean does not count as an integer.
"""

import datetime as dt
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from fouri.io import app_data_dir

SEPARATORS = ("/", "\\")


@dataclass(frozen=True)
class KeptModel:
    """A kept fine-tuned Cellpose model, as read from the model's `model.json` file.

    Attributes
    ----------
    name : str
        The name of the model's directory, as given in Segment nuclei's `model` setting.
    created : dt.datetime
        The creation time, `created` in `model.json`.
    experiment_key : str
        The key of the experiment trained on, `experiment_key` in `model.json`.
    wells : dict[str, list[int]]
        The 0-based round indices of the rounds trained on, keyed by well, `wells` in `model.json`.
    path : Path
        The path to the Cellpose model file, `<models_dir>/<name>/models/model`.
    """

    name: str
    created: dt.datetime
    experiment_key: str
    wells: dict[str, list[int]]
    path: Path


def models_dir() -> Path:
    """Return the kept models' directory, `models/cellpose` in `fouri.io.app_data_dir`."""
    return app_data_dir() / "models" / "cellpose"


def kept_models() -> tuple[list[KeptModel], list[str]]:
    """List the readable kept models and the directory names of the unreadable kept models.

    Returns
    -------
    models : list[KeptModel]
        The readable kept models, sorted by `created`, then by name, in descending order. Empty when
        `models_dir` does not exist.
    skipped : list[str]
        The directory names of the unreadable kept models, sorted by name. Empty when `models_dir`
        does not exist.
    """
    if not models_dir().exists():
        return [], []
    subdirs = [d for d in models_dir().iterdir() if not d.name.endswith(".partial") and (d / "model.json").exists()]

    models = []
    skipped = []
    for directory in subdirs:
        try:
            model = _read_kept_model(directory)
        except (KeyError, ValueError, TypeError):
            skipped.append(directory.name)
        else:
            models.append(model)

    models.sort(key=lambda model: (model.created, model.name), reverse=True)
    skipped.sort()
    return models, skipped


def model_path(name: str) -> Path:
    """Return the path to the model file of a readable kept model.

    Parameters
    ----------
    name : str
        The name of the kept model's directory in `models_dir` (e.g., `20261117T204206`).

    Returns
    -------
    Path
        `<models_dir>/<name>/models/model`

    Raises
    ------
    FileNotFoundError
        If `name` ends in `.partial` or the directory does not have a `model.json` file (the message
        says the model is not on this PC), or if the kept model is not readable (the message says
        the `model.json` file is corrupted).

    Notes
    -----
    The model file is not checked for existence.
    """
    directory = models_dir() / name
    if directory.name.endswith(".partial") or not (directory / "model.json").exists():
        raise FileNotFoundError(f"Model {name} is not on this PC.")

    try:
        model = _read_kept_model(directory)
    except (KeyError, ValueError, TypeError) as err:
        raise FileNotFoundError(f"Model {name} cannot be used. Its model.json file is corrupted.") from err

    return model.path


def shown_name(model: KeptModel) -> str:
    """Return a kept model's display name (e.g., `Fine-tuned 2026-11-17 20:42 [test: B02, C02]`)."""
    return f"Fine-tuned {model.created:%Y-%m-%d %H:%M} [{model.experiment_key}: {', '.join(model.wells)}]"


def delete_model(name: str) -> None:
    """Delete a kept model, raising `FileNotFoundError` if `name` is not a kept model."""
    directory = models_dir() / name
    if (
        name in ("", ".", "..")
        or directory.name != name
        or any(separator in name for separator in SEPARATORS)
        or name.endswith(".partial")
        or not (directory / "model.json").is_file()
    ):
        raise FileNotFoundError(f"Model {name} is not on this PC.")
    shutil.rmtree(directory)


def _read_kept_model(directory: Path) -> KeptModel:
    with open(directory / "model.json", encoding="utf-8") as fh:
        model = json.load(fh)

    created = dt.datetime.fromisoformat(model["created"])
    experiment_key = model["experiment_key"]
    wells = model["wells"]
    config = model["config"]
    squares = model["squares"]
    n_epochs = model["n_epochs"]

    if not isinstance(experiment_key, str):
        raise TypeError(
            f"{directory / 'model.json'} contains an invalid type for key 'experiment_key': "
            f"expected str, got {type(experiment_key)}."
        )
    if not isinstance(config, str):
        raise TypeError(
            f"{directory / 'model.json'} contains an invalid type for key 'config': expected str, got {type(config)}."
        )
    if not isinstance(squares, int) or isinstance(squares, bool):
        raise TypeError(
            f"{directory / 'model.json'} contains an invalid type for key 'squares': "
            f"expected int, got {type(squares)}."
        )

    if not isinstance(n_epochs, int) or isinstance(n_epochs, bool):
        raise TypeError(
            f"{directory / 'model.json'} contains an invalid type for key 'n_epochs': "
            f"expected int, got {type(n_epochs)}."
        )

    wells_checks = (
        isinstance(wells, dict)
        and all(isinstance(key, str) for key in wells)
        and all(isinstance(val, list) for val in wells.values())
        and all(isinstance(v, int) and not isinstance(v, bool) for val in wells.values() for v in val)
    )
    if not wells_checks:
        raise TypeError(
            f"{directory / 'model.json'} contains invalid types for the 'wells' dict. Must be dict[str, list[int]]."
        )

    return KeptModel(
        name=directory.name,
        path=directory / "models" / "model",
        experiment_key=experiment_key,
        wells=wells,
        created=created,
    )
