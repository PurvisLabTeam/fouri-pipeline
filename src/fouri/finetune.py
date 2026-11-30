"""Fine-tuning of Cellpose-SAM on hand-edited nucleus segmentation for the Fine-tune Cellpose step.

`finetune_cellpose` is the Fine-tune Cellpose step. `training_squares` lists the training squares
for the hand-edited rounds (`fouri.segment`) of a set of wells. `Square` is the position of a
training square in a round.

Notes
-----
A kept model is a directory in `fouri.models.models_dir` that has a `model.json` file and a name
not ending in `.partial`. `finetune_cellpose` writes a kept model for each training run, named
after the creation time in ISO 8601 basic format (e.g., `20261117T204206`). The directory contains
two files:

- `models/model`: the Cellpose model file, as written by `cellpose.train.train_seg`.
- `model.json`: the record of the training run.

The keys of `model.json`:

- `created`: the creation time in ISO 8601 format to the second, local time without a UTC offset.
- `experiment_key`: the experiment's key (`Experiment.key`).
- `config`: the path to the experiment's `experiment.json` file (`Experiment.config_path`).
- `wells`: the sorted 0-based round indices of the rounds with a training square, keyed by well.
  Only the wells with a training square are listed.
- `squares`: the number of training squares found, the squares excluded by Cellpose included.
- `n_epochs`: the number of training epochs.

    {"created": "2026-11-17T20:42:06", "experiment_key": "test",
     "config": "/data/4i/experiment.json", "wells": {"B02": [0, 2], "C02": [1]},
     "squares": 3, "n_epochs": 100}

While training runs, the directory is named `<name>.partial`, `<name>` being the creation time. A
directory in `fouri.models.models_dir` ending in `.partial` is an unfinished model.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import shutil
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

import numpy.typing as npt
import scipy.ndimage as ndi
import tifffile

from fouri.config import Experiment
from fouri.io import alignment_paths, label_path, original_label_path
from fouri.models import KeptModel, models_dir, shown_name
from fouri.report import progress, say

if TYPE_CHECKING:
    from tqdm.auto import tqdm

SQUARE_SIZE: Final[int] = 300
LEFTOVER_AGE: Final[dt.timedelta] = dt.timedelta(hours=24)


@dataclass(frozen=True)
class Square:
    """A training square (`training_squares`) located in a hand-edited round (`fouri.segment`).

    Attributes
    ----------
    well : str
        The well, zero-padded (e.g., `B02`).
    round_index : int
        The 0-based round index.
    rows : slice
        The rows of the square in the round's images, `SQUARE_SIZE` rows long.
    columns : slice
        The columns of the square in the round's images, `SQUARE_SIZE` columns long.
    """

    well: str
    round_index: int
    rows: slice
    columns: slice


class _TrainingLog(logging.Handler):
    def __init__(self, bar: tqdm[Any], squares: int) -> None:
        super().__init__()
        self.bar = bar
        self.squares = squares
        self.epoch_line = False

    def emit(self, record: logging.LogRecord) -> None:
        text = record.getMessage()
        epoch, _, rest = text.partition(",")
        if epoch.isdigit() and "train_loss=" in rest:
            self.bar.update(int(epoch) + 1 - self.bar.n)
            self.epoch_line = True

        elif "removing from train set" in text:
            removed = int(text.split()[0])
            fewest = text.partition("(")[2].partition(")")[0]
            if removed == self.squares:
                raise ValueError(f"Every square has fewer than {fewest} nuclei, which is the minimum Cellpose allows.")
            say(f"Cellpose excluded {removed} of {self.squares} squares with fewer than {fewest} nuclei.")


def training_squares(exp: Experiment, wells: Sequence[str]) -> list[Square]:
    """List the training squares for the corrected regions in the hand-edited rounds of the wells.

    A hand-edited round is a round with an original Cellpose label file (`fouri.segment`). A
    corrected region is a 4-connected region (pixels sharing an edge excluding pixels on a diagonal)
    of the pixels where the round's label file differs from the original Cellpose label file. Each
    training square is `SQUARE_SIZE` by `SQUARE_SIZE` pixels, centered on the bounding box of a
    corrected region. A square that would extend past an edge of the label image is moved inside the
    image. Along an axis shorter than `SQUARE_SIZE`, the square starts at 0 and extends past the
    image.

    Only the rounds in the well's round table are read. `fouri.io.read_round_table` raises
    `FileNotFoundError` for a well without a round table file.

    Parameters
    ----------
    exp : Experiment
        The Experiment that holds the files.
    wells : Sequence[str]
        The wells, zero-padded (e.g., `B02`).

    Returns
    -------
    list[Square]
        The training squares, ordered by well as in `wells`, then by round index.

    Notes
    -----
    `wells` is not checked against `well_list`. The alignment channel images are not read.
    """
    squares = []
    for well in wells:
        for round_index, _ in enumerate(alignment_paths(exp, well)):
            orig_path = original_label_path(exp, well, round_index)
            if not orig_path.exists():
                continue

            saved = tifffile.imread(label_path(exp, well, round_index))
            original = tifffile.imread(orig_path)

            differences, _ = ndi.label(saved != original)
            bboxes = ndi.find_objects(differences)
            squares.extend(
                [
                    Square(
                        well=well,
                        round_index=round_index,
                        rows=_square_span(box[0], saved.shape[0]),
                        columns=_square_span(box[1], saved.shape[1]),
                    )
                    for box in bboxes
                    if isinstance(box, tuple)
                ]
            )

    return squares


def finetune_cellpose(exp: Experiment, n_epochs: int = 100, wells: Sequence[str] | None = None) -> Path:
    """Fine-tune Cellpose-SAM on the training squares of the chosen wells and keep the model.

    `n_epochs` is checked first. `Experiment.choose_wells` then raises `ValueError` for a well not
    in `well_list`. The CUDA GPU is checked before any file is read. `training_squares` lists the
    training squares. `fouri.io.read_round_table` raises `FileNotFoundError` for a chosen well
    without a round table file. A chosen well without a training square is reported and excluded.
    The numbers of squares, rounds, and wells trained on are reported.

    Each square is cropped from the round's alignment channel image and label file. A copy of
    Cellpose-SAM is trained on every square with `cellpose.train.train_seg`, with no square held
    out. Training uses Cellpose's default settings except `n_epochs`. Cellpose excludes each square
    with fewer nuclei than Cellpose's `min_train_masks`. The number of squares excluded is reported.
    When Cellpose excludes every square, training ends with `ValueError`.

    Before training, each unfinished model (a directory ending in `.partial`) in
    `fouri.models.models_dir` is removed when the directory and every path in the directory were
    last modified more than `LEFTOVER_AGE` ago. The directories removed are reported by name. Each
    unfinished model modified within `LEFTOVER_AGE` is kept and reported by name.

    The kept model's directory is written as `<name>.partial`, `<name>` being the creation time. The
    directory is renamed to `<name>` after `model.json` is written. The layout of the directory is
    in the module's `Notes`. The directory `<name>.partial` is removed if loading Cellpose,
    training, writing `model.json`, or the rename raises. `Path.mkdir` raises `FileExistsError` when
    `<name>.partial` exists.

    A handler on the `cellpose.train` logger advances the progress bar at each epoch line of
    Cellpose's training log. An epoch line starts with the epoch number and a comma and contains
    `train_loss=`. Cellpose logs an epoch line at epoch 0, epoch 5, and every 10th epoch.
    `Stopped` from the bar ends training at the next epoch line. The bar is advanced to `n_epochs`
    when training ends. When no epoch line is recognized, a message reports that the bar did not
    move and that Stop did not work, with the Cellpose version. The kept model is reported by the
    name `fouri.models.shown_name` returns.

    Parameters
    ----------
    exp : Experiment
        The Experiment that holds the wells.
    n_epochs : int, default=100
        The number of training epochs. Must be at least 1.
    wells : Sequence[str] | None, default=None
        The wells to train on. None for every well in `well_list`.

    Returns
    -------
    Path
        The path to the kept model's directory.

    Raises
    ------
    ValueError
        If `n_epochs` is below 1, or no chosen well has a training square (the message names the
        chosen wells).
    RuntimeError
        If no CUDA GPU is available to PyTorch.
    FileExistsError
        If a file or directory named after the creation time exists in `fouri.models.models_dir`.
        No directory is created.
    """
    if n_epochs < 1:
        raise ValueError(f"n_epochs must be >= 1; got {n_epochs}")

    wells = exp.choose_wells(wells)

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("GPU not detected, which is required for fine-tuning.")

    squares = training_squares(exp, wells)
    if squares == []:
        raise ValueError(f"No hand-edited segmentation masks exist for: {', '.join(wells)}.")

    wells_rounds_to_train: defaultdict[str, set[int]] = defaultdict(set)
    grouped: defaultdict[tuple[str, int], list[Square]] = defaultdict(list)
    for square in squares:
        wells_rounds_to_train[square.well].add(square.round_index)
        grouped[(square.well, square.round_index)].append(square)

    trained = {well: sorted(rounds) for well, rounds in wells_rounds_to_train.items()}
    missing = [well for well in wells if well not in trained]
    if missing:
        say(f"No corrections found for wells: {', '.join(missing)}, skipping...")

    say(
        f"Fine-tuning on {len(squares)} squares across {sum(len(rounds) for rounds in trained.values())} "
        f"rounds and {len(trained)} wells ({', '.join(trained.keys())})"
    )

    train_data: list[npt.NDArray[Any]] = []
    train_labels: list[npt.NDArray[Any]] = []
    for square_group, grouped_squares in grouped.items():
        well, round_index = square_group
        image = tifffile.imread(alignment_paths(exp, well)[round_index])
        label = tifffile.imread(label_path(exp, well, round_index))

        train_data.extend(image[square.rows, square.columns].copy() for square in grouped_squares)
        train_labels.extend(label[square.rows, square.columns].copy() for square in grouped_squares)

    if models_dir().exists():
        leftovers = [d for d in models_dir().iterdir() if d.name.endswith(".partial")]
        cutoff = (dt.datetime.now() - LEFTOVER_AGE).timestamp()
        to_remove = []
        for directory in leftovers:
            newest = max(path.stat().st_mtime for path in [directory, *directory.rglob("*")])
            if newest > cutoff:
                say(
                    f"Kept {directory.name}: changed less than a day ago, so another fine-tune may still be "
                    "writing it."
                )
            else:
                to_remove.append(directory)
        for directory in to_remove:
            shutil.rmtree(directory)
        if to_remove:
            say(f"Removed unfinished model(s): {', '.join(d.name for d in to_remove)}.")

    created = dt.datetime.now().replace(microsecond=0)
    created_name = f"{created:%Y%m%dT%H%M%S}"
    final_dir = models_dir() / created_name
    if final_dir.exists():
        raise FileExistsError(f"A model with the name {created_name} already exists or is being made on this PC.")
    partial = final_dir.with_suffix(".partial")
    partial.mkdir(parents=True, exist_ok=False)
    try:
        from cellpose import models, train

        model = models.CellposeModel(gpu=True)
        with progress(desc="Fine-tuning", unit="epoch", total=n_epochs) as bar:
            handler = _TrainingLog(bar, len(squares))
            logger = logging.getLogger("cellpose.train")
            old_level = logger.level
            logger.setLevel(logging.INFO)
            logger.addHandler(handler)

            try:
                train.train_seg(
                    model.net, train_data, train_labels, save_path=partial, model_name="model", n_epochs=n_epochs
                )
                bar.update(n_epochs - bar.n)
                if handler.epoch_line is False:
                    say(
                        "Cellpose's training log was not recognized, so the bar did not move and Stop does not work. "
                        f"The model was still trained and kept (cellpose v{metadata.version('cellpose')})."
                    )
            finally:
                logger.removeHandler(handler)
                logger.setLevel(old_level)

        model_json = {
            "created": created.isoformat(),
            "experiment_key": exp.key,
            "config": str(exp.config_path),
            "wells": trained,
            "squares": len(squares),
            "n_epochs": n_epochs,
        }
        with open(partial / "model.json", "w", encoding="utf-8") as fh:
            json.dump(model_json, fh, indent=2)

        partial.rename(final_dir)

    except BaseException:
        shutil.rmtree(partial)
        raise

    kept = KeptModel(
        name=created_name, created=created, experiment_key=exp.key, wells=trained, path=final_dir / "models" / "model"
    )

    say(f"Kept the model as {shown_name(kept)}.")

    return final_dir


def _square_span(box: slice, size: int) -> slice:
    center = (box.stop + box.start) // 2
    start = max(0, min(center - SQUARE_SIZE // 2, size - SQUARE_SIZE))
    stop = start + SQUARE_SIZE

    return slice(start, stop)
