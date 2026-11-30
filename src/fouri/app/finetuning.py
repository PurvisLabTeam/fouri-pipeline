"""Corrected regions and deletion of kept models for the Models page.

`corrected_regions` counts the corrected regions of the hand-edited rounds
(`fouri.finetune.training_squares`). `delete_model` deletes a kept model (`fouri.finetune`).
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass

from fouri.config import Experiment
from fouri.finetune import training_squares
from fouri.io import read_round_table
from fouri.models import models_dir

SEPARATORS = ("/", "\\")


@dataclass(frozen=True)
class Regions:
    """Corrected regions counted over the experiment's wells for fine-tuning."""

    count: int
    rounds: dict[str, list[str]]


def corrected_regions(exp: Experiment) -> Regions:
    """Count corrected regions and the rounds with a region in each well that has a round table."""
    count = 0
    rounds: dict[str, list[str]] = {}
    for well in exp.choose_wells(None):
        try:
            table = read_round_table(exp, well)
        except FileNotFoundError:
            continue
        squares = training_squares(exp, [well])
        if not squares:
            continue
        names = table.query("is_align_channel").sort_values("round_index")["round_name"].astype(str).tolist()
        count += len(squares)
        rounds[well] = [names[index] for index in sorted({square.round_index for square in squares})]
    return Regions(count, rounds)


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
