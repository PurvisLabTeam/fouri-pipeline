"""Rigid alignment of rounds onto the anchor round, for Align rounds and the hand alignment.

`find_transforms` is the Align rounds step. `register_round` registers the label image of a single
round onto the anchor round's label image. `rescale_transform` scales the shift of a transform.
`move_to_round` and `move_to_anchor` move an image between the anchor round's frame and a round's
frame. `round_index_of` returns the round index of a round to align by hand. `fit_hand_alignment`
fits a hand alignment to clicked cells. `save_manual_transform` writes a hand alignment to the
transforms file. `transform_to_napari` converts a saved transform to a napari affine.

Notes
-----
The transforms file for a well holds the rigid transform matrix for each round, in the layout
given in `fouri.io.load_transforms`.

A "hand alignment" is a round's transform fitted to pairs of the same cells clicked in the round
and in the anchor round, in the alignment viewer (`fouri.viewers.alignment.AlignmentViewer`).

A round's "napari affine" is the `affine` of the round's layer in the alignment viewer, shaped
(3, 3). The napari affine maps (row, column, 1) pixel coordinates in the round to those in the
anchor round. The round's transform is the inverse of the napari affine, with the axes reordered
from (row, column) to (x, y).
"""

import functools
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
import pandas as pd
from pystackreg import StackReg
from skimage.transform import EuclideanTransform, downscale_local_mean
from tifffile import imread

from fouri.config import Experiment
from fouri.io import label_path, label_paths, load_transforms, read_round_table, save_transforms
from fouri.parallel import Dropped, Failed, check_results, parallel_map
from fouri.report import say, say_skipped


def register_round(
    anchor_path: str | Path, moving_path: str | Path, downscale_factor: int = 1
) -> npt.NDArray[np.float64]:
    """Register the label image of a round onto the anchor round's label image with StackReg.

    Each label (segmentation mask) image is read as a binary image, true at each nucleus pixel.
    Both images are downscaled by `downscale_factor` along each axis, each pixel the mean of a block
    (`skimage.transform.downscale_local_mean`). The transform is a rigid-body registration
    (rotation and shift) by `pystackreg.StackReg`. The shift is then multiplied by
    `downscale_factor` (`rescale_transform`). `downscale_local_mean` raises `ValueError` for a
    `downscale_factor` below 1.

    Parameters
    ----------
    anchor_path : str | Path
        The path to the anchor round's label file.
    moving_path : str | Path
        The path to the round's label file.
    downscale_factor : int, default=1
        The factor by which both images are downscaled for registration. 1 registers at full size.

    Returns
    -------
    npt.NDArray[np.float64]
        The rigid transform matrix, shaped (3, 3), in full-size pixel coordinates. The matrix maps
        (x, y, 1) pixel coordinates in the anchor round to those in the round.
    """
    anchor = imread(anchor_path) > 0
    moving = imread(moving_path) > 0
    anchor = downscale_local_mean(anchor, (downscale_factor, downscale_factor))  # type: ignore[no-untyped-call]
    moving = downscale_local_mean(moving, (downscale_factor, downscale_factor))  # type: ignore[no-untyped-call]

    aligner = StackReg(StackReg.RIGID_BODY)
    matrix = aligner.register(anchor, moving)

    return rescale_transform(matrix, downscale_factor)


def _register_pair(paths: tuple[Path, Path], downscale_factor: int) -> npt.NDArray[np.float64]:
    """Register one (anchor, moving) pair.

    `parallel_map` passes each job as a single argument.
    """
    return register_round(*paths, downscale_factor=downscale_factor)


def rescale_transform(matrix: npt.NDArray[np.float64], factor: float) -> npt.NDArray[np.float64]:
    """Return a copy of a transform with only the shift multiplied by `factor`."""
    rescaled = matrix.copy()
    rescaled[..., :2, -1] *= factor
    return rescaled


def move_to_round(labels: npt.NDArray[Any], transform: npt.NDArray[np.float64]) -> npt.NDArray[Any]:
    """Move an image from the anchor round's frame into a round's frame.

    Each pixel of `labels` is moved by `transform`, with nearest-neighbor interpolation
    (`cv2.warpAffine`). A pixel of the result that maps outside `labels` is 0.

    Parameters
    ----------
    labels : npt.NDArray[Any]
        A 2D image of integers or booleans in the anchor round's frame (e.g., a label image).
    transform : npt.NDArray[np.float64]
        The round's transform, shaped (3, 3), as read by `fouri.io.load_transforms`. Must not
        contain NaN.

    Returns
    -------
    npt.NDArray[Any]
        The image in the round's frame, in the shape and dtype of `labels`.

    Notes
    -----
    The warp is computed in `float32`. An integer above `2**24` may not be kept exactly.
    """
    return cv2.warpAffine(
        labels.astype(np.float32),
        np.linalg.inv(transform)[:2],
        labels.shape[::-1],
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
    ).astype(labels.dtype)


def move_to_anchor(labels: npt.NDArray[Any], transform: npt.NDArray[np.float64]) -> npt.NDArray[Any]:
    """Move an image from a round's frame into the anchor round's frame.

    Each pixel of `labels` is moved by the inverse of `transform`, with nearest-neighbor
    interpolation (`cv2.warpAffine`). A pixel of the result that maps outside `labels` is 0.

    Parameters
    ----------
    labels : npt.NDArray[Any]
        A 2D image of integers or booleans in the round's frame (e.g., a label image).
    transform : npt.NDArray[np.float64]
        The round's transform, shaped (3, 3), as read by `fouri.io.load_transforms`. Must not
        contain NaN.

    Returns
    -------
    npt.NDArray[Any]
        The image in the anchor round's frame, in the shape and dtype of `labels`.

    Notes
    -----
    The warp is computed in `float32`. An integer above `2**24` may not be kept exactly.
    """
    return cv2.warpAffine(
        labels.astype(np.float32),
        transform[:2],
        labels.shape[::-1],
        flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
    ).astype(labels.dtype)


def find_transforms(
    exp: Experiment,
    downscale_factor: int = 2,
    n_workers: int | None = None,
    overwrite: bool = False,
    wells: Sequence[str] | None = None,
) -> dict[str, npt.NDArray[np.float64]]:
    """Align the rounds of the chosen wells onto the anchor round and write the transforms files.

    Registers each round other than the anchor round (`Experiment.anchor_round`) onto the anchor
    round with `register_round`, in spawned processes (`parallel_map`). The label files are those
    listed by `fouri.io.label_paths`. A round whose saved transform does not contain NaN, a hand
    alignment included, is skipped unless `overwrite` is True. A transforms file with fewer rounds
    than the round table keeps its rounds. The rounds beyond the file are aligned. Reports the wells
    with rounds skipped and, with `overwrite`, the wells whose transforms are replaced. With no
    round to align and no well refused, reports so and returns. If the only round present is the
    anchor, and there are no saved alignments (or `overwrite` is True), the identity matrix is
    written for the anchor round.

    A chosen well is refused, recorded as failed, and excluded from the work when the well does not
    have a round table file, when the well's label files do not match the rounds of the round
    table, or when the round table does not have the anchor round. Without `overwrite`, a well is
    also refused when the transforms file has more rounds than the round table, or when the anchor
    round's matrix is missing or is not the identity matrix. The checks run in this order. The
    refusal message is that of the first failed check. The message for label files that do not
    match names the rounds without a label file and the label files for rounds not in the round
    table. The other wells are aligned.

    Just before a well's transforms file is written, the file is read again. Only the rounds
    computed in this run are written over the file. A round whose matrix in the file changed while
    the step ran (e.g., a hand alignment) keeps the matrix in the file. These rounds are reported
    after the last well. Every file written has one matrix per round of the round table, with the
    identity matrix at the anchor round. A well with multiple rounds and no computed round is not
    written.

    A round whose registration raises an error is recorded as failed, with the round's name in the
    message. The rounds computed are written when other rounds fail or the step is stopped. After
    the files are written, `check_results` raises `StepFailed` naming each refused and failed well,
    or `Stopped` when the step is stopped before every round's job is submitted.
    `Experiment.choose_wells` raises `ValueError` for a well not in `well_list`.

    Parameters
    ----------
    exp : Experiment
        The Experiment that holds the wells.
    downscale_factor : int, default=2
        The factor by which the label images are downscaled for registration, passed to
        `register_round`. 1 registers at full size.
    n_workers : int | None, default=None
        The number of worker processes, capped at the number of rounds to align. None for
        `fouri.parallel.worker_count`.
    overwrite : bool, default=False
        If True, align every round other than the anchor round, hand alignments included.
    wells : Sequence[str] | None, default=None
        The wells to align. None for every well in `well_list`.

    Returns
    -------
    dict[str, npt.NDArray[np.float64]]
        The transforms of each chosen well, keyed by well, sorted by plate row, then by column.
        Each array is shaped (rounds, 3, 3) and indexed by round index.

    Notes
    -----
    `downscale_factor` is not checked before the work starts. A value below 1 fails every round
    (`register_round`).
    """
    anchor_round = exp.anchor_round
    paths_of: dict[str, list[Path]] = {}
    round_names: dict[str, list[str]] = {}  # each well's round names, in round order
    transforms: dict[str, npt.NDArray[np.float64]] = {}
    planned: dict[str, npt.NDArray[np.float64]] = {}
    replaced: list[str] = []
    refused: list[Failed] = []  # wells set up wrongly, each with the first check it fails
    for well in exp.choose_wells(wells):
        labels = label_paths(exp.segmented, well)
        try:
            df = read_round_table(exp, well)
        except FileNotFoundError as error:
            refused.append(Failed(well, str(error)))
            continue

        rounds_df = df["round_index"].unique()
        n_rounds = len(rounds_df)
        expected_paths = [label_path(exp, well, index) for index in rounds_df]
        missing = [index for index, path in zip(rounds_df, expected_paths, strict=True) if path not in labels]
        extra = [path for path in labels if path not in expected_paths]
        if missing or extra:
            message = ""
            trailer = ""
            if missing:
                missing_names = [str(df[df["round_index"] == idx]["round_name"].iloc[0]) for idx in missing]
                message += f"Missing label file for round(s): {', '.join(missing_names)}. "
                trailer += "Segment this well again"
            if extra:
                message += (
                    "The following extra files were found for rounds not listed in the round table: "
                    f"{', '.join(ex.name for ex in extra)}. "
                )
                trailer = trailer + " and remove the extra file(s)" if trailer != "" else "Remove the extra file(s)"
            message = message + trailer + "."
            refused.append(Failed(well, message))
            continue

        if anchor_round not in rounds_df:
            refused.append(
                Failed(
                    well,
                    f"no label image for the anchor round, round {anchor_round}. Rounds count from 0: 0 is the "
                    "first round in info_exp.csv.",
                )
            )
            continue

        well_transforms = _unaligned(n_rounds, anchor_round)
        try:
            saved = load_transforms(exp, well)
        except FileNotFoundError:
            saved = None  # nothing aligned yet
        if saved is not None:
            if overwrite:
                replaced.append(well)
            elif len(saved) > n_rounds:
                refused.append(
                    Failed(
                        well,
                        f"{len(saved)} rounds saved, {n_rounds} rounds in the well. Align this well again "
                        "with Overwrite; that also replaces rounds aligned by hand.",
                    )
                )
                continue
            elif anchor_round >= len(saved) or not np.allclose(saved[anchor_round], np.eye(3)):
                refused.append(
                    Failed(
                        well,
                        f"transforms saved with a different anchor round than round {anchor_round}. Align this "
                        "well again with Overwrite; that also replaces rounds aligned by hand.",
                    )
                )
                continue
            else:
                well_transforms[: len(saved)] = saved

        well_planned = _unaligned(n_rounds, anchor_round)
        if saved is not None:
            saved_rows = saved[: len(well_planned)]
            well_planned[: len(saved_rows)] = saved_rows

        paths_of[well] = sorted(expected_paths)
        round_names[well] = df.sort_values("round_index")["round_name"].unique().tolist()
        transforms[well] = well_transforms
        planned[well] = well_planned

        if n_rounds == 1 and (saved is None or overwrite):
            save_transforms(exp, well, well_transforms)

    jobs = [
        (well, r, labels[anchor_round], label)
        for well, labels in paths_of.items()
        for r, label in enumerate(labels)
        if r != anchor_round and np.isnan(transforms[well][r]).any()
    ]

    if not jobs:
        if refused:
            check_results(refused, unit="well")  # raises StepFailed naming them
        say(
            "Every round is already aligned. Run Align rounds with Overwrite on to align the rounds again; "
            "rounds aligned by hand are replaced too."
        )
        return transforms

    skipped = []
    for well, labels in paths_of.items():
        rounds_to_align = len(labels) - 1  # the anchor is never aligned
        n_skipped = rounds_to_align - sum(job[0] == well for job in jobs)
        if n_skipped > 0:
            skipped.append(f"{well} ({n_skipped} of {rounds_to_align} rounds)")
    say_skipped(done="aligned", skipped=skipped)
    if replaced:
        say(f"Replacing the saved alignments of {', '.join(replaced)}, including any rounds aligned by hand")

    pairs = [(j[2], j[3]) for j in jobs]
    results = parallel_map(
        function=functools.partial(_register_pair, downscale_factor=downscale_factor),
        items=pairs,
        desc="Aligning images",
        unit="image",
        n_workers=n_workers,
        names=[j[0] for j in jobs],
    )
    outcomes: list[object] = []  # the results, with each failed pair's error naming its round
    computed: dict[str, dict[int, npt.NDArray[np.float64]]] = {}
    for job, result in zip(jobs, results, strict=True):
        well, rnd, _, _ = job
        if isinstance(result, Failed):
            outcomes.append(Failed(result.item, f"round {round_names[well][rnd]}: {result.error}"))
            continue
        outcomes.append(result)
        if isinstance(result, Dropped):
            continue
        computed.setdefault(well, {})[rnd] = result

    hand_saved: dict[str, list[int]] = {}
    for well, rounds in computed.items():
        try:
            current = load_transforms(exp, well)
        except FileNotFoundError:
            current = planned[well]
        written = _unaligned(len(planned[well]), anchor_round)
        current_rows = current[: len(written)]
        written[: len(current_rows)] = current_rows
        written[anchor_round] = np.eye(3)
        for rnd, matrix in rounds.items():
            if np.array_equal(written[rnd], planned[well][rnd], equal_nan=True):
                written[rnd] = matrix
            else:
                hand_saved.setdefault(well, []).append(rnd)
        save_transforms(exp, well, written)
        transforms[well] = written

    if hand_saved:
        say(
            "The following well(s) were aligned by hand while this step ran and were not overwritten: "
            f"{', '.join(f'{w} (round(s) {", ".join(str(r) for r in rounds)})' for w, rounds in hand_saved.items())}."
        )

    check_results([*refused, *outcomes], unit="well")
    return transforms


def _unaligned(n_rounds: int, anchor_round: int) -> npt.NDArray[np.float64]:
    """Return a not-yet-aligned well's transforms: NaN for every round, identity for the anchor."""
    transforms = np.full((n_rounds, 3, 3), np.nan)
    transforms[anchor_round] = np.eye(3)
    return transforms


def round_index_of(round_table: pd.DataFrame, round_name: str, anchor_round: int, well: str) -> int:
    """Return the 0-based round index of a round to align by hand, given the round's name.

    Parameters
    ----------
    round_table : pd.DataFrame
        The well's round table, as read by `fouri.io.read_round_table`.
    round_name : str
        The round's name, as listed in the round table (e.g., `R2`).
    anchor_round : int
        The 0-based round index of the anchor round (`Experiment.anchor_round`).
    well : str
        The well, zero-padded (e.g., `B02`), named in the error message.

    Returns
    -------
    int
        The round's 0-based round index, from the first row of the round table with `round_name`.

    Raises
    ------
    ValueError
        If the round table does not have a round named `round_name` (the message lists the round
        names of the round table), or the round is the anchor round.
    """
    matches = round_table[round_table["round_name"] == round_name]["round_index"]

    if matches.empty:
        raise ValueError(
            f"Round {round_name} was not found in the round table for well {well}. "
            "The table has the following rounds: "
            f"{', '.join(str(name) for name in round_table['round_name'].unique())}"
        )

    round_index = int(matches.iloc[0])
    if round_index == anchor_round:
        raise ValueError(
            f"{round_name} is the anchor round. Every other round is aligned onto the anchor round; "
            "choose another round to align."
        )
    return round_index


def fit_hand_alignment(
    anchor_points: npt.NDArray[np.float64], round_points: npt.NDArray[np.float64]
) -> tuple[npt.NDArray[np.float64], float] | None:
    """Fit a round's napari affine to the same cells clicked in the round and in the anchor round.

    The points are paired in click order: the first anchor point with the first round point, and so
    on. The points beyond the shorter array are not used. The fit is the rigid transform (rotation
    and shift) that minimizes the squared distances between the paired points, as estimated by
    `skimage.transform.EuclideanTransform.from_estimate`.

    Parameters
    ----------
    anchor_points : npt.NDArray[np.float64]
        The (row, column) pixel coordinates of the cells clicked in the anchor round, shaped
        (points, 2), in click order.
    round_points : npt.NDArray[np.float64]
        The (row, column) pixel coordinates of the same cells clicked in the round, shaped
        (points, 2), in click order.

    Returns
    -------
    tuple[npt.NDArray[np.float64], float] | None
        The round's napari affine, shaped (3, 3), and the mean distance in pixels between the
        paired points after the fit. None when fewer than 2 pairs are given or the estimation fails
        (e.g., every round point at one position).
    """
    n_pairs = min(len(anchor_points), len(round_points))
    if n_pairs < 2:
        return None
    moving, fixed = round_points[:n_pairs], anchor_points[:n_pairs]
    transform = EuclideanTransform.from_estimate(moving, fixed)
    if not transform:
        return None
    mismatch = float(np.mean(transform.residuals(moving, fixed)))
    return transform.params, mismatch


def _swap_xy(matrix: npt.NDArray[Any]) -> npt.NDArray[Any]:
    swap_order = [1, 0, 2]
    return matrix[np.ix_(swap_order, swap_order)]


def save_manual_transform(
    exp: Experiment, well: str, round_index: int, napari_affine: npt.NDArray[np.float64]
) -> Path:
    """Write a hand alignment for a single (round, well) to the well's transforms file.

    The round's transform is computed from `napari_affine` as defined in the module's `Notes`. The
    transform replaces the round's matrix in the transforms file. The other rounds' matrices are
    unchanged. When the transforms file does not exist, the file is created with a matrix of NaN
    for every round of the round table and the identity matrix at the anchor round.
    `fouri.io.read_round_table` then raises `FileNotFoundError` if the round table file does not
    exist. A file with fewer rounds than `round_index + 1` is extended with matrices of NaN up to
    `round_index`.

    Parameters
    ----------
    exp : Experiment
        The Experiment that holds the files.
    well : str
        The well, zero-padded (e.g., `B02`).
    round_index : int
        The 0-based round index of the round aligned.
    napari_affine : npt.NDArray[np.float64]
        The round's napari affine, shaped (3, 3), as returned by `fit_hand_alignment`.

    Returns
    -------
    Path
        The path of the transforms file written.

    Notes
    -----
    `round_index` is not checked against the anchor round or the round table. The anchor round's
    matrix in the file is not checked.
    """
    manual = np.linalg.inv(_swap_xy(napari_affine))
    try:
        transforms = load_transforms(exp, well)
    except FileNotFoundError:
        n_rounds = read_round_table(exp, well)["round_index"].nunique()
        transforms = _unaligned(n_rounds, exp.anchor_round)
    if len(transforms) <= round_index:
        padding = np.full((round_index + 1 - len(transforms), 3, 3), np.nan)
        transforms = np.concatenate([transforms, padding])
    transforms[round_index] = manual
    return save_transforms(exp, well, transforms)


def transform_to_napari(transform: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Return the napari affine of a round's saved transform, as defined in the module's `Notes`."""
    return _swap_xy(np.linalg.inv(transform))
