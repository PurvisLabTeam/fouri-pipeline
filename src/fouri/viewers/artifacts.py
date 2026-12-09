"""The mask editor: artifact masks painted by hand on each round of a well.

`ArtifactViewer` shows each channel of a round as the converted image, the painted artifacts, and
the outline of the final mask (`fouri.artifacts.grow_artifacts`), over the outline of the round's
other channels' final masks, the other rounds' saved final masks moved into the round, and the
anchor round's nuclei moved into the round. The edited channel is the channel chosen in the Channel
dropdown. A stroke, polygon, rectangle, or ellipse touching no artifact is a new artifact with a
spread and pad of 0. A stroke, polygon, rectangle, or ellipse touching artifacts at an edge or a
corner joins the artifact with the lowest number. A polygon, rectangle, or ellipse is kept as drawn
and becomes the selected artifact. The count line gives the number of the anchor round's cells,
nuclei touching the image border excluded, covered by the final masks
(`fouri.artifacts.remove_covered`): the round shown as grown, the other rounds as saved. The editor
reads the converted images, the well's transforms, the anchor round's label (segmentation mask)
file, and each round's mask record and artifact mask file. Save writes both mask files of each round
with unsaved edits, the mask record with `edited` true and the round's `min_size`, in the layout
given in the module `Notes` of `fouri.artifacts`. A failed write of the artifact mask file restores
the round's previous mask record, or removes the new mask record when the round had none. A round is
refused with `ValueError` when the round's mask record cannot be read or holds a `min_size` other
than a whole number from 0 to 200, or when a channel's painted artifacts are missing from the
artifact mask file or differ in shape from the round's images.
"""

import inspect
import json
import os
import zipfile
from collections import defaultdict
from collections.abc import Callable, Generator, Iterable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy.ndimage as ndi
from magicgui.widgets import CheckBox, ComboBox, Label, PushButton, RangeSlider, Slider, Widget
from napari.layers import Image, Labels, Shapes
from napari.layers.base._base_constants import ActionType
from napari.utils.colormaps import AVAILABLE_COLORMAPS, CyclicLabelColormap
from qtpy.QtCore import QTimer
from skimage.segmentation import clear_border
from tifffile import TiffFile, imread

from fouri import io
from fouri.align import move_to_anchor, move_to_round
from fouri.artifacts import excess_over_background, grow_artifacts
from fouri.measure import measure_wells
from fouri.rings import make_rings
from fouri.viewers.base import BaseViewer, KeyboardShortcuts
from fouri.viewers.segmentation import (
    CLICK_MODES,
    DRAG_PIXELS,
    FILL,
    IMAGE_COLORMAP,
    KEY_CLEAR,
    KEY_DELETE,
    OUTLINE_WIDTH,
    OUTLINES,
    SELECTED_COLORS,
    _colormaps,
    _contrast_limits,
    _contrast_range,
    _show_as,
)

MASK_COLORS: CyclicLabelColormap = CyclicLabelColormap(colors=["transparent", "red"])
CELL_COLORS: CyclicLabelColormap = CyclicLabelColormap(colors=["transparent", "cyan"])
OTHER_ROUND_COLORS: CyclicLabelColormap = CyclicLabelColormap(colors=["transparent", "orange"])

SPREAD_RANGE = (0, 6)
PAD_RANGE = (0, 20)
MIN_SIZE_RANGE = (0, 200)
MIN_SIZE_START = 25
ARTIFACT_OPACITY = 0.5
OTHER_CHANNELS_OPACITY = 0.5
CELLS_OPACITY = 0.7
CELLS_FILL_OPACITY = 0.4
KEY_REDO = "Ctrl+Shift+Z"
PAINT_MODES = ("paint", "fill", "polygon")
OFF = "Off"
KEY_CHANNEL_PREVIOUS = "Up"
KEY_CHANNEL_NEXT = "Down"
KEY_CHANNEL_FIRST = "Shift+Up"
KEY_CHANNEL_LAST = "Shift+Down"
KEY_ROUND_PREVIOUS = "PageUp"
KEY_ROUND_NEXT = "PageDown"
KEY_ROUND_FIRST = "Shift+PageUp"
KEY_ROUND_LAST = "Shift+PageDown"
FIT_NOISE_WIDTHS = 3
FIT_TOOLTIP = "Keeps the pixels more than 3 noise widths above the local background."
COUNT_NOTICE = "Includes cells at image edges and blank areas; Measure cells already excludes these cells."

_MEASURE_DEFAULTS = inspect.signature(measure_wells).parameters
RING_WIDTH: int = _MEASURE_DEFAULTS["ring_width"].default
RING_GAP: int = _MEASURE_DEFAULTS["ring_gap"].default

Values = dict[int, tuple[int, int]]
Box = tuple[slice, slice]
Piece = tuple[Box, npt.NDArray[np.bool_]]
Packed = tuple[npt.NDArray[np.uint8], tuple[int, ...]]


@dataclass
class _Channel:
    artifacts: Labels
    spread: int
    pad: int
    values: Values
    boxes: dict[int, Box]

    @property
    def highest(self) -> int:
        return max(self.boxes, default=0)


@dataclass
class _Round:
    index: int
    align_signal: str
    paths: dict[str, Path]
    channels: dict[str, _Channel]
    min_size: int


@dataclass
class _Masks:
    outlines: dict[str, npt.NDArray[np.uint16]]
    finals: dict[str, npt.NDArray[np.bool_]]
    channel_values: dict[str, tuple[int, int]]
    artifact_values: dict[str, Values]
    min_size: int


class ArtifactViewer(BaseViewer):
    """The mask editor, opened on a well. `ValueError` for an unusable mask file or mask record."""

    title = "Artifact masks"

    rounds: dict[str, _Round]
    images: dict[str, Image]
    grown: dict[str, Labels]
    excess: dict[str, Future[tuple[npt.NDArray[np.float32], float]]]
    finals: dict[str, npt.NDArray[np.bool_]]
    pieces: dict[str, dict[int, Piece]]
    final_outlines: dict[str, npt.NDArray[np.uint8]]
    shown: str | None
    colormaps: dict[str, str]
    edited: str
    selection: list[int]
    changed: set[str]
    moved: dict[str, npt.NDArray[Any]]
    anchor_nuclei: npt.NDArray[Any] | None
    saved_covered: dict[str, set[int]]
    live_covered: set[int]
    no_count: str | None
    highlight: Labels
    other_channels: Labels
    cells: Labels
    cells_picker: ComboBox
    channel_picker: ComboBox
    colormap_picker: ComboBox
    contrast_slider: RangeSlider
    other_masks_box: CheckBox
    other_rounds: Labels
    other_rounds_line: Label
    shapes: Shapes | None
    transforms: npt.NDArray[np.float64] | None
    spread_slider: Slider
    pad_slider: Slider
    min_size_slider: Slider
    count_line: Label
    count_notice: Label

    _pending: dict[str, _Masks]
    _cell_boxes: list[Any] | None
    _saved_unions: dict[str, Packed | str | None]
    _edits_due: set[tuple[str, str]]
    _strokes_due: dict[tuple[str, str], list[tuple[list[Any], bool]]]
    _filling_shape: bool
    _mode_before_shape: str
    _quiet: bool
    _pool: ThreadPoolExecutor

    def _build_layers(self) -> None:
        self.rounds = {}
        self.images = {}
        self.grown = {}
        self.excess = {}
        self.finals = {}
        self.pieces = {}
        self.final_outlines = {}
        self.shown = None
        self.colormaps = {}
        self.edited = ""
        self.selection = []
        self.changed = set()
        self.moved = {}
        self.anchor_nuclei = None
        self.saved_covered = {}
        self.no_count = None
        self._pending = {}
        self.live_covered = set()
        self._cell_boxes = None
        self._saved_unions = {}
        self.transforms = None
        self._edits_due = set()
        self._strokes_due = {}
        self._filling_shape = False
        self._mode_before_shape = "pan_zoom"
        self._quiet = False
        self._pool = ThreadPoolExecutor(max_workers=min(8, os.cpu_count() or 1))
        self.cells = self.viewer.add_labels(np.zeros((1, 1), dtype=np.uint8), name="cells", colormap=CELL_COLORS)
        self.cells.editable = False
        _show_as(self.cells, OUTLINES, CELLS_OPACITY, CELLS_FILL_OPACITY)
        self.other_rounds = self.viewer.add_labels(
            np.zeros((1, 1), dtype=np.uint8), name="other rounds", colormap=OTHER_ROUND_COLORS
        )
        self.other_rounds.editable = False
        self.other_channels = self.viewer.add_labels(
            np.zeros((1, 1), dtype=np.uint8),
            name="other channels",
            colormap=MASK_COLORS,
            opacity=OTHER_CHANNELS_OPACITY,
        )
        self.other_channels.editable = False
        self.highlight = self.viewer.add_labels(
            np.zeros((1, 1), dtype=np.uint8), name="selected artifacts", colormap=SELECTED_COLORS, opacity=0.5
        )
        self.highlight.editable = False
        self.shapes = None
        qt_viewer = self.viewer.window._qt_viewer
        qt_viewer.layers.setVisible(False)
        qt_viewer.layerButtons.setVisible(False)
        self.viewer.layers.selection.events.active.connect(self._on_active)

    def _extra_pickers(self) -> list[Widget]:
        self.channel_picker = ComboBox(choices=[], label="Channel")
        self.channel_picker.changed.connect(self._select_channel)
        return [self.channel_picker]

    def _tool_widgets(self) -> list[Widget]:
        delete_button = PushButton(text=f"Delete artifact ({KEY_DELETE})")
        delete_button.changed.connect(self.delete_artifacts)
        rectangle_button = PushButton(text="Rectangle")
        rectangle_button.changed.connect(lambda: self._start_shape("add_rectangle"))
        ellipse_button = PushButton(text="Ellipse")
        ellipse_button.changed.connect(lambda: self._start_shape("add_ellipse"))
        fit_button = PushButton(text="Fit to signal", tooltip=FIT_TOOLTIP)
        fit_button.changed.connect(self.fit_to_signal)

        self.spread_slider = Slider(
            value=SPREAD_RANGE[0], min=SPREAD_RANGE[0], max=SPREAD_RANGE[1], step=1, tracking=False, label="Spread"
        )
        self.pad_slider = Slider(
            value=PAD_RANGE[0], min=PAD_RANGE[0], max=PAD_RANGE[1], step=1, tracking=False, label="Pad (px)"
        )
        self.min_size_slider = Slider(
            value=MIN_SIZE_START,
            min=MIN_SIZE_RANGE[0],
            max=MIN_SIZE_RANGE[1],
            step=1,
            tracking=False,
            label="Smallest artifact kept (px)",
        )
        self.spread_slider.changed.connect(self.set_spread)
        self.pad_slider.changed.connect(self.set_pad)
        self.min_size_slider.changed.connect(self.set_min_size)
        self.cells_picker = ComboBox(choices=[OUTLINES, FILL, OFF], value=OUTLINES, label="Cells")
        self.cells_picker.changed.connect(self._show_cells_as)
        self.other_masks_box = CheckBox(value=True, text="Other masks")
        self.other_masks_box.changed.connect(self._show_other_masks)
        names = [IMAGE_COLORMAP, *sorted(name for name in AVAILABLE_COLORMAPS if name != IMAGE_COLORMAP)]
        self.colormap_picker = ComboBox(choices=names, value=IMAGE_COLORMAP, label="Colormap")
        self.colormap_picker.changed.connect(self._set_colormap)
        self.contrast_slider = RangeSlider(min=0, max=1, value=(0, 1), label="Contrast")
        self.contrast_slider.changed.connect(self._set_contrast)

        self.other_rounds_line = Label(value="", label="")
        self.other_rounds_line.visible = False
        self.count_line = Label(value="", label="")
        self.count_notice = Label(value=COUNT_NOTICE, label="")
        for line in (self.other_rounds_line, self.count_line, self.count_notice):
            line.native.setWordWrap(True)

        return [
            delete_button,
            rectangle_button,
            ellipse_button,
            fit_button,
            self.spread_slider,
            self.pad_slider,
            self.min_size_slider,
            self.colormap_picker,
            self.contrast_slider,
            self.cells_picker,
            self.other_masks_box,
            self.other_rounds_line,
            self.count_line,
            self.count_notice,
        ]

    def _extra_keys(self) -> dict[str, Callable[[], None]]:
        return {
            KEY_DELETE: self.delete_artifacts,
            KEY_REDO: self._redo,
            KEY_CHANNEL_PREVIOUS: lambda: self._step_vertical(-1),
            KEY_CHANNEL_NEXT: lambda: self._step_vertical(1),
            KEY_CHANNEL_FIRST: lambda: self._go_to_channel(0),
            KEY_CHANNEL_LAST: lambda: self._go_to_channel(len(self.channel_picker.choices) - 1),
            KEY_ROUND_PREVIOUS: lambda: self.step_round(-1),
            KEY_ROUND_NEXT: lambda: self.step_round(1),
            KEY_ROUND_FIRST: lambda: self._go_to_round(0),
            KEY_ROUND_LAST: lambda: self._go_to_round(len(self.round_names) - 1),
        }

    def _navigation_shortcuts(self) -> list[str]:
        keys = KeyboardShortcuts
        return [
            "Up / Down: previous / next channel",
            "Shift+Up / Shift+Down: first / last channel",
            "Page Up / Page Down: previous / next round",
            "Shift+Page Up / Shift+Page Down: first / last round",
            f"{keys.WELL_PREVIOUS} / {keys.WELL_NEXT}: previous / next well",
            f"{keys.WELL_FIRST} / {keys.WELL_LAST}: first / last well",
        ]

    def _step_vertical(self, step: int) -> None:
        choices = list(self.channel_picker.choices)
        if self.edited in choices:
            self._go_to_channel(choices.index(self.edited) + step)

    def _go_to_channel(self, index: int) -> None:
        choices = list(self.channel_picker.choices)
        if 0 <= index < len(choices) and choices[index] != self.edited:
            self.channel_picker.value = choices[index]

    def _extra_shortcuts(self) -> list[str]:
        return [
            "Click: select an artifact",
            "Shift+click: add or remove an artifact",
            f"{KEY_CLEAR} or click the background: clear the selection",
            "Drag: pan",
            f"{KEY_DELETE}: delete the selected artifacts",
        ]

    def _round_choices(self, round_table: pd.DataFrame) -> list[str]:
        choices = [name for name, _, _ in _round_rows(round_table)]
        if not choices:
            raise ValueError("There are no rounds to edit.")
        return choices

    def _start_round(self) -> str | None:
        rounds = io.read_info_file(self.exp)
        return str(rounds.iloc[self.exp.anchor_round]["round_name"])

    def _load_well(self, well: str, round_table: pd.DataFrame) -> None:
        moved, saved_covered, no_count, anchor_nuclei = self._count_inputs(well, round_table)
        pending: dict[str, _Masks] = {}
        if self.shown is not None:
            choices = self._round_choices(round_table)
            target = self.shown if self.shown in choices else choices[0]
            pending[target] = self._read_round_masks(well, round_table, target)

        if self.images:
            self.colormaps |= _colormaps(self.images)
        self._drop_shapes()
        self._quiet = True
        try:
            for round_ in self.rounds.values():
                for channel in round_.channels.values():
                    self.viewer.layers.remove(channel.artifacts)
            for layer in [*self.images.values(), *self.grown.values()]:
                self.viewer.layers.remove(layer)
        finally:
            self._quiet = False
        for future in self.excess.values():
            future.cancel()

        self.rounds = {}
        self.images = {}
        self.grown = {}
        self.excess = {}
        self.finals = {}
        self.pieces = {}
        self.final_outlines = {}
        self.shown = None
        self.selection = []
        self.changed = set()
        self.highlight.data = np.zeros((1, 1), dtype=np.uint8)
        _show_readonly(self.other_channels, np.zeros((1, 1), dtype=np.uint8))
        _show_readonly(self.cells, np.zeros((1, 1), dtype=np.uint8))
        _show_readonly(self.other_rounds, np.zeros((1, 1), dtype=np.uint8))
        try:
            self.transforms = io.load_transforms(self.exp, well)
        except FileNotFoundError:
            self.transforms = None
        self._saved_unions = {}
        self.moved = moved
        self.anchor_nuclei = anchor_nuclei
        self.saved_covered = saved_covered
        self.no_count = no_count
        self._pending = pending
        self._edits_due = set()
        self._strokes_due = {}

    def _load_round(self, round_name: str) -> None:
        index, align_signal = self._round_info(round_name)
        paths = self._round_paths(round_name)
        self._drop_shapes()
        masks = None
        if round_name not in self.rounds:
            masks = self._pending.pop(round_name, None) or self._read_round_masks(
                self.well, self.round_table, round_name
            )
        images = {signal: imread(path) for signal, path in paths.items()}

        first_round = not self.images
        if self.images:
            self.colormaps |= _colormaps(self.images)
        chosen = self.edited if self.edited in images else align_signal

        self._quiet = True
        try:
            if masks is not None:
                self.rounds[round_name] = self._make_round(round_name, index, align_signal, paths, masks)
            round_ = self.rounds[round_name]

            for layer in [*self.images.values(), *self.grown.values()]:
                self.viewer.layers.remove(layer)
            for future in self.excess.values():
                future.cancel()

            self.images = {}
            self.grown = {}
            self.excess = {}
            self.finals = {}
            self.pieces = {}
            self.final_outlines = {}
            self._cell_boxes = None
            _show_readonly(self.other_channels, np.zeros((1, 1), dtype=np.uint8))
            _show_readonly(self.cells, self._moved_nuclei(index))
            for signal, image in images.items():
                visible = signal == chosen
                layer = Image(
                    image,
                    name=f"{round_name} {signal}",
                    colormap=self.colormaps.get(signal, IMAGE_COLORMAP),
                    contrast_limits=_contrast_limits(image),
                    visible=visible,
                )
                layer.contrast_limits_range = _contrast_range(image)
                self.viewer.layers.insert(0, layer)
                self.images[signal] = layer
                self.excess[signal] = self._pool.submit(excess_over_background, image)

                grown = self.viewer.add_labels(
                    np.zeros(image.shape, dtype=np.uint8),
                    name=f"{round_name} {signal} grown",
                    colormap=MASK_COLORS,
                    visible=visible,
                )
                grown.editable = False
                self.grown[signal] = grown

            for name, other in self.rounds.items():
                for signal, channel in other.channels.items():
                    channel.artifacts.visible = name == round_name and signal == chosen

            self.viewer.layers.move(self.viewer.layers.index(self.highlight), len(self.viewer.layers))
            self.shown = round_name
            self.edited = chosen
            self.selection = []
            self.viewer.layers.selection.active = round_.channels[chosen].artifacts
            with self.channel_picker.changed.blocked():
                self.channel_picker.choices = list(images)
                self.channel_picker.value = chosen
            with self.min_size_slider.changed.blocked():
                self.min_size_slider.value = round_.min_size
        finally:
            self._quiet = False

        self._show_selection()
        self._show_values()
        self._show_image_controls()
        self._regrow(list(round_.channels))
        self._update_count()
        self._show_other_rounds()
        if first_round:
            self.viewer.reset_view()
        self.prompt("Choose a tool, or paint.")

    def _make_round(
        self, round_name: str, index: int, align_signal: str, paths: dict[str, Path], masks: _Masks
    ) -> _Round:
        channels: dict[str, _Channel] = {}
        for signal in paths:
            layer = self.viewer.add_labels(
                masks.outlines[signal],
                name=f"{round_name} {signal} artifacts",
                colormap=MASK_COLORS,
                opacity=ARTIFACT_OPACITY,
                visible=False,
            )
            layer.events.paint.connect(
                lambda event, round_name=round_name, signal=signal: self._on_paint(round_name, signal, event.value)
            )
            layer.mouse_drag_callbacks.append(self._on_click)
            layer.bind_key(KeyboardShortcuts.UNDO, lambda _layer: self.undo(), overwrite=True)
            layer.bind_key(KEY_REDO, lambda _layer: self._redo(), overwrite=True)
            layer.events.mode.connect(lambda _event, layer=layer: self._on_mode(layer))
            self._bind_clear(layer)

            spread, pad = masks.channel_values[signal]
            saved = masks.artifact_values[signal]
            boxes = _boxes(masks.outlines[signal])
            values = {number: saved.get(number, (spread, pad)) for number in boxes}
            channels[signal] = _Channel(artifacts=layer, spread=spread, pad=pad, values=values, boxes=boxes)
        return _Round(index=index, align_signal=align_signal, paths=paths, channels=channels, min_size=masks.min_size)

    def save(self) -> None:
        """Write the mask files of each round with unsaved edits, re-raising a write error."""
        self._flush_edits()
        unsaved = self._unsaved_rounds()
        if not unsaved:
            self.prompt(f"{self.well} has no unsaved edits.")
            return
        for round_name in unsaved:
            round_ = self.rounds[round_name]
            finals = self._finals_for(round_name)
            record = {
                "edited": True,
                "min_size": round_.min_size,
                "masks": {
                    signal: {
                        "spread": channel.spread,
                        "pad": channel.pad,
                        "artifacts": {
                            str(number): {"spread": channel.values[number][0], "pad": channel.values[number][1]}
                            for number in _present(channel.artifacts.data)
                        },
                    }
                    for signal, channel in round_.channels.items()
                },
            }
            mask_path = io.mask_path(self.exp, self.well, round_.index)
            mask_path.parent.mkdir(parents=True, exist_ok=True)
            record_path = io.mask_record_path(self.exp, self.well, round_.index)
            previous = record_path.read_bytes() if record_path.exists() else None
            with io.atomic_write(record_path) as partial, open(partial, "w", encoding="utf-8") as fh:
                json.dump(record, fh, indent=2)
            arrays = {
                f"{prefix}{signal}": array
                for signal, channel in round_.channels.items()
                for prefix, array in (
                    ("final_", finals[signal]),
                    ("outlines_", np.asarray(channel.artifacts.data, dtype=np.uint16)),
                )
            }
            try:
                io.write_npz(mask_path, arrays)
            except Exception:
                _put_back(record_path, previous)
                raise
            self.changed.discard(round_name)
            self._saved_unions.pop(round_name, None)
            if round_name in self.moved:
                self.saved_covered[round_name] = _covered(self.moved[round_name], finals.values())

        self._update_count()
        self._show_other_rounds()
        self.prompt(
            f"Saved {', '.join(unsaved)} for {self.well}. "
            f"To remove the cells these masks cover, run Measure cells on {self.well} with Overwrite on, "
            "then Build cell table."
        )

    def undo(self) -> None:
        """Undo the last change to the edited channel's artifacts and regrow the final mask."""
        channel = self._edited_channel()
        if channel is None or self.shown is None:
            return
        self._flush_edits()
        history = channel.artifacts._undo_history
        item = history[-1] if history else None
        channel.artifacts.undo()
        self._after_edit(self.shown, self.edited, [] if item is None else [item])

    def _redo(self) -> None:
        channel = self._edited_channel()
        if channel is None or self.shown is None:
            return
        self._flush_edits()
        history = channel.artifacts._redo_history
        item = history[-1] if history else None
        channel.artifacts.redo()
        self._after_edit(self.shown, self.edited, [] if item is None else [item])

    def _unsaved_rounds(self) -> list[str]:
        unsaved = []
        for round_name in self.round_names:
            if round_name not in self.changed or round_name not in self.rounds:
                continue
            round_ = self.rounds[round_name]
            saved = self._read_round_masks(self.well, self.round_table, round_name)
            if round_.min_size != saved.min_size:
                unsaved.append(round_name)
                continue
            for signal, channel in round_.channels.items():
                data = np.asarray(channel.artifacts.data)
                default = saved.channel_values[signal]
                if not np.array_equal(data, saved.outlines[signal]) or any(
                    channel.values[number] != saved.artifact_values[signal].get(number, default)
                    for number in _present(data)
                ):
                    unsaved.append(round_name)
                    break
        return unsaved

    def delete_artifacts(self) -> None:
        """Delete the selected artifacts of the edited channel, or prompt when none is selected."""
        channel = self._edited_channel()
        if channel is None:
            return
        if not self.selection:
            self.prompt("Select an artifact first.")
            return
        deleted = self.selection
        self.selection = []
        layer = channel.artifacts
        layer.data_setitem(np.nonzero(np.isin(layer.data, deleted)), 0)
        if self.shown is not None:
            self._after_edit(self.shown, self.edited)
        self._show_values()
        self.prompt(f"Deleted {_artifact_list(deleted)} in {self.edited}.")

    def fit_to_signal(self) -> None:
        """Keep the pixels above 3 noise widths in the selected artifacts, else in all artifacts."""
        channel = self._edited_channel()
        if channel is None or self.shown is None:
            return
        self._flush_edits()
        data = np.asarray(channel.artifacts.data)
        boxes = {number: box for number, box in enumerate(ndi.find_objects(data), start=1) if box is not None}
        present = list(boxes)
        if not present:
            self.prompt(f"{self.edited} has no artifacts to fit.")
            return
        targets = [number for number in self.selection if number in present] or present
        excess, noise = self.excess[self.edited].result()
        fitted: list[int] = []
        emptied: list[int] = []
        rows: list[npt.NDArray[np.intp]] = []
        cols: list[npt.NDArray[np.intp]] = []
        for number in targets:
            box = boxes[number]
            mine = data[box] == number
            dim = mine & ~(excess[box] > FIT_NOISE_WIDTHS * noise)
            if np.array_equal(dim, mine):
                emptied.append(number)
                continue
            fitted.append(number)
            dim_rows, dim_cols = np.nonzero(dim)
            rows.append(dim_rows + box[0].start)
            cols.append(dim_cols + box[1].start)
        if any(len(part) for part in rows):
            channel.artifacts.data_setitem((np.concatenate(rows), np.concatenate(cols)), 0)
            self._after_edit(self.shown, self.edited)
        self.prompt(_fit_prompt(self.edited, fitted, emptied))

    def select_artifact(self, number: int, *, add: bool) -> None:
        """Select artifact `number`, toggled in the selection when `add`. 0 clears the selection."""
        channel = self._edited_channel()
        if channel is None:
            return
        if number == 0:
            self._clear_selection()
            return
        if not add:
            self.selection = [number]
        elif number in self.selection:
            self.selection.remove(number)
        else:
            self.selection.append(number)
        self._show_selection()
        self._show_values()
        if self.selection:
            self.prompt(
                f"Selected {_artifact_list(self.selection)} in {self.edited}. "
                "Shift+click more, Delete to delete them, move Spread and Pad, or press Fit to signal."
            )
        else:
            self.prompt("Choose a tool, or paint.")

    def set_spread(self, spread: int) -> None:
        """Set the spread of the selected artifacts, else of every artifact in the round shown."""
        self._set_values(spread=int(spread))

    def set_pad(self, pad: int) -> None:
        """Set the pad of the selected artifacts, else of every artifact in the round shown."""
        self._set_values(pad=int(pad))

    def set_min_size(self, min_size: int) -> None:
        """Set the round shown's minimum artifact size in pixels and mark the round unsaved."""
        if self.shown is None:
            return
        round_ = self.rounds[self.shown]
        round_.min_size = int(min_size)
        self.changed.add(self.shown)
        self._regrow(list(round_.channels))
        self._update_count()

    def _set_values(self, *, spread: int | None = None, pad: int | None = None) -> None:
        if self.shown is None:
            return
        round_ = self.rounds[self.shown]
        if self.selection:
            targets = {self.edited: self.selection}
        else:
            targets = {signal: list(channel.values) for signal, channel in round_.channels.items()}
        for signal, numbers in targets.items():
            values = round_.channels[signal].values
            for number in numbers:
                old_spread, old_pad = values[number]
                values[number] = (old_spread if spread is None else spread, old_pad if pad is None else pad)
        self.changed.add(self.shown)
        region = self._regrow(
            [signal for signal, numbers in targets.items() if numbers],
            {signal: set(numbers) for signal, numbers in targets.items()},
        )
        self._update_count(region)

    def _on_paint(self, round_name: str, signal: str, item: list[Any]) -> None:
        key = (round_name, signal)
        layer = self.rounds[round_name].channels[signal].artifacts
        self._strokes_due.setdefault(key, []).append((item, self._filling_shape or layer.mode == "polygon"))
        if key in self._edits_due:
            return
        self._edits_due.add(key)
        QTimer.singleShot(0, lambda: self._run_due_edit(key))

    def _run_due_edit(self, key: tuple[str, str]) -> None:
        if key in self._edits_due:
            self._after_edit(*key)

    def _flush_edits(self) -> None:
        for key in list(self._edits_due):
            self._after_edit(*key)

    def _after_edit(self, round_name: str, signal: str, items: Iterable[list[Any]] = ()) -> None:
        key = (round_name, signal)
        self._edits_due.discard(key)
        if round_name not in self.rounds or signal not in self.rounds[round_name].channels:
            self._strokes_due.pop(key, None)
            return
        channel = self.rounds[round_name].channels[signal]
        data = np.asarray(channel.artifacts.data)
        numbers: set[int] = set()
        shape: int | None = None
        for item in items:
            numbers |= _track(channel, data, item)
        while key in self._strokes_due:
            for item, is_shape in self._strokes_due.pop(key):
                stroke = self._number_stroke(round_name, signal, item)
                numbers |= _track(channel, data, item)
                if is_shape and stroke is not None:
                    shape = stroke[2]
        self._edits_due.discard(key)
        self.changed.add(round_name)
        if channel.artifacts.mode in PAINT_MODES:
            channel.artifacts.selected_label = channel.highest + 1
        if round_name != self.shown:
            return
        if signal == self.edited:
            self._show_selection()
        region = self._regrow([signal], {signal: numbers})
        self._update_count(region)
        if shape is not None and signal == self.edited and shape in channel.boxes:
            self.select_artifact(shape, add=False)

    def _number_stroke(
        self, round_name: str, signal: str, item: list[Any]
    ) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], int] | None:
        channel = self.rounds[round_name].channels[signal]
        layer = channel.artifacts
        data = np.asarray(layer.data)
        stroke = _stroke_of(item, data)
        if stroke is None:
            return None
        rows, cols, before, label = stroke
        touched = _touched(data, rows, cols, before)
        if touched:
            target = min(touched)
        elif label > channel.highest:
            target = label
        else:
            target = channel.highest + 1
        atoms: list[Any] = []
        if target != label:
            atoms.append(((rows, cols), data[rows, cols].copy(), target))
            data[rows, cols] = target
        merged = sorted(touched - {target})
        if merged:
            indices = np.nonzero(np.isin(data, merged))
            atoms.append((indices, data[indices].copy(), target))
            data[indices] = target
        if atoms:
            item.extend(atoms)
            _show_region(layer, _union_box([_bounds(*atom[0]) for atom in atoms]))
        if not touched:
            channel.values[target] = (0, 0)
        return rows, cols, target

    def _on_mode(self, layer: Labels) -> None:
        self._bind_clear(layer)
        if layer.mode in PAINT_MODES:
            layer.selected_label = int(np.asarray(layer.data).max()) + 1

    def _start_shape(self, mode: str) -> None:
        channel = self._edited_channel()
        if channel is None:
            return
        self._quiet = True
        try:
            if self.shapes is None:
                self._mode_before_shape = str(channel.artifacts.mode)
                self.shapes = self.viewer.add_shapes(name="shapes", ndim=2, edge_color="red", face_color="transparent")
                self.shapes.events.data.connect(self._on_shape)
            self.shapes.mode = mode
            self.viewer.layers.selection.active = self.shapes
        finally:
            self._quiet = False

    def _on_shape(self, event: Any) -> None:
        if event.action == ActionType.ADDED:
            QTimer.singleShot(0, self._fill_shapes)

    def _fill_shapes(self) -> None:
        shapes = self.shapes
        if shapes is None or not len(shapes.data):
            return
        channel = self._edited_channel()
        masks = shapes.to_masks(mask_shape=channel.artifacts.data.shape) if channel is not None else []
        self._drop_shapes()
        if channel is None:
            return
        layer = channel.artifacts
        self.viewer.layers.selection.active = layer
        layer.mode = self._mode_before_shape
        filled = np.logical_or.reduce(masks) if len(masks) else None
        if filled is not None and filled.any():
            self._filling_shape = True
            try:
                layer.data_setitem(np.nonzero(filled), channel.highest + 1)
            finally:
                self._filling_shape = False

    def _drop_shapes(self) -> None:
        shapes = self.shapes
        if shapes is None:
            return
        self.shapes = None
        if shapes in self.viewer.layers:
            self._quiet = True
            try:
                self.viewer.layers.remove(shapes)
            finally:
                self._quiet = False

    def _drop_unused_shapes(self) -> None:
        if self.shapes is not None and self.viewer.layers.selection.active is not self.shapes:
            self._drop_shapes()

    def _regrow(self, signals: list[str], numbers: dict[str, set[int]] | None = None) -> Box | None:
        if self.shown is None or not signals:
            return None
        round_ = self.rounds[self.shown]
        chosen = numbers or {}
        if len(signals) == 1:
            regions = {signals[0]: self._grow_pieces(round_, signals[0], chosen.get(signals[0]))}
        else:
            futures = {
                signal: self._pool.submit(self._grow_pieces, round_, signal, chosen.get(signal)) for signal in signals
            }
            regions = {signal: future.result() for signal, future in futures.items()}
        for signal, region in regions.items():
            final = self.finals[signal]
            if signal not in self.final_outlines or region == _whole(final.shape):
                self.final_outlines[signal] = _outline(final)
                self.grown[signal].data = self.final_outlines[signal]
            elif region is not None:
                _show_region(self.grown[signal], _outline_into(self.final_outlines[signal], final, region))
        if set(signals) - {self.edited}:
            self._show_other_channels()
        changed = [region for region in regions.values() if region is not None]
        return _union_box(changed) if changed else None

    def _grow_pieces(self, round_: _Round, signal: str, numbers: set[int] | None) -> Box | None:
        channel = round_.channels[signal]
        data = np.asarray(channel.artifacts.data)
        dirty: list[Box] = []
        if numbers is None or signal not in self.finals:
            self.pieces[signal] = {}
            self.finals[signal] = np.zeros(data.shape, dtype=np.bool_)
            numbers = set(channel.boxes)
            dirty.append(_whole(data.shape))
        pieces = self.pieces[signal]
        values = _with_defaults(channel)
        for number in numbers:
            old = pieces.pop(number, None)
            if old is not None:
                dirty.append(old[0])
            box = channel.boxes.get(number)
            if box is None:
                continue
            excess, noise = self.excess[signal].result()
            piece = _grow_artifact(data, number, box, excess, noise, values[number], round_.min_size)
            if piece is not None:
                pieces[number] = piece
                dirty.append(piece[0])
        if not dirty:
            return None
        region = _union_box(dirty)
        final = self.finals[signal]
        final[region] = False
        for box, mask in pieces.values():
            overlap = _overlap(box, region)
            if overlap is not None:
                final[overlap] |= mask[_relative(overlap, box)]
        return region

    def _show_other_channels(self) -> None:
        others = [final for signal, final in self.finals.items() if signal != self.edited and final.any()]
        if not others:
            _show_readonly(self.other_channels, np.zeros((1, 1), dtype=np.uint8))
            return
        _show_readonly(self.other_channels, _outline(np.logical_or.reduce(others)))

    def _finals_for(self, round_name: str) -> dict[str, npt.NDArray[np.bool_]]:
        if round_name == self.shown:
            return dict(self.finals)
        round_ = self.rounds[round_name]
        finals: dict[str, npt.NDArray[np.bool_]] = {}
        for signal, channel in round_.channels.items():
            _sync_values(channel)
            data = np.asarray(channel.artifacts.data)
            if not data.any():
                finals[signal] = np.zeros(data.shape, dtype=np.bool_)
                continue
            excess, noise = excess_over_background(imread(round_.paths[signal]))
            finals[signal] = grow_artifacts(data, excess, noise, _with_defaults(channel), min_size=round_.min_size)
        return finals

    def _update_count(self, region: Box | None = None) -> None:
        if self.no_count is not None or self.shown is None:
            self.count_line.value = self.no_count or ""
            self.count_notice.visible = False
            return
        cells = self.moved[self.shown]
        if region is None or self._cell_boxes is None or region == _whole(cells.shape):
            self.live_covered = _covered(cells, self.finals.values())
            if self._cell_boxes is None:
                self._cell_boxes = ndi.find_objects(cells)
        else:
            for number in np.unique(cells[region]):
                if number == 0:
                    continue
                box = self._cell_boxes[number - 1]
                own = cells[box] == number
                if any((final[box] & own).any() for final in self.finals.values()):
                    self.live_covered.add(int(number))
                else:
                    self.live_covered.discard(int(number))
        live = self.live_covered
        others = set().union(*(cells for name, cells in self.saved_covered.items() if name != self.shown))
        self.count_line.value = (
            f"These masks cover {len(live | others):,} cells in {self.well} ({len(live):,} in {self.shown})."
        )
        self.count_notice.visible = True

    def _show_other_rounds(self) -> None:
        if self.shown is None:
            return
        line, union = self._other_rounds_union(self.rounds[self.shown].index)
        self.other_rounds_line.value = line
        self.other_rounds_line.visible = bool(line)
        if union is None:
            _show_readonly(self.other_rounds, np.zeros((1, 1), dtype=np.uint8))
        else:
            _show_readonly(self.other_rounds, _outline(union))

    def _other_rounds_union(self, shown_index: int) -> tuple[str, npt.NDArray[np.bool_] | None]:
        transforms = self.transforms
        if transforms is None:
            return (
                f"Other rounds' masks not drawn: {self.well} has no alignment. Run Align rounds on {self.well}.",
                None,
            )
        if not _aligned(transforms, shown_index):
            return (
                f"Other rounds' masks not drawn: {self.shown} is not aligned. Run Align rounds on {self.well}.",
                None,
            )
        left_out: list[tuple[str, str]] = []
        union: npt.NDArray[np.bool_] | None = None
        for name, index, _ in _round_rows(self.round_table):
            if name == self.shown:
                continue
            if not _aligned(transforms, index):
                left_out.append((name, "not aligned"))
                continue
            saved = self._saved_union(name, index, transforms)
            if isinstance(saved, str):
                left_out.append((name, saved))
            elif saved is not None:
                unpacked = _unpack(saved)
                union = unpacked if union is None else union | unpacked
        if union is not None and shown_index != self.exp.anchor_round:
            union = move_to_round(union, transforms[shown_index])
        if not left_out:
            return "", union
        named = _and_list([f"{name} ({reason})" for name, reason in left_out])
        line = f"Other rounds' masks not drawn for {named}."
        if any(reason == "not aligned" for _, reason in left_out):
            line += f" Run Align rounds on {self.well}."
        return line, union

    def _saved_union(self, round_name: str, index: int, transforms: npt.NDArray[np.float64]) -> Packed | str | None:
        if round_name in self._saved_unions:
            return self._saved_unions[round_name]
        saved: Packed | str | None = None
        if io.mask_path(self.exp, self.well, index).exists():
            try:
                masks = self._read_round_masks(self.well, self.round_table, round_name, outlines=False, finals=True)
            except (ValueError, OSError, zipfile.BadZipFile):
                saved = "masks file can't be read"
            else:
                finals = [final for final in masks.finals.values() if final.any()]
                if finals:
                    union = np.logical_or.reduce(finals)
                    if index != self.exp.anchor_round:
                        union = move_to_anchor(union, transforms[index])
                    saved = _pack(union)
        self._saved_unions[round_name] = saved
        return saved

    def _moved_nuclei(self, index: int) -> npt.NDArray[Any]:
        if self.anchor_nuclei is None or self.transforms is None:
            return np.zeros((1, 1), dtype=np.uint8)
        if index == self.exp.anchor_round:
            return self.anchor_nuclei
        return move_to_round(self.anchor_nuclei, self.transforms[index])

    def _count_inputs(
        self, well: str, round_table: pd.DataFrame
    ) -> tuple[dict[str, npt.NDArray[Any]], dict[str, set[int]], str | None, npt.NDArray[Any] | None]:
        rows = _round_rows(round_table)
        try:
            transforms = io.load_transforms(self.exp, well)
        except FileNotFoundError:
            return {}, {}, f"No count: {well} has no alignment. Run Align rounds on {well}.", None
        unaligned = [
            name for name, index, _ in rows if index >= len(transforms) or bool(np.isnan(transforms[index]).any())
        ]
        if unaligned:
            verb = "is" if len(unaligned) == 1 else "are"
            return (
                {},
                {},
                f"No count: {', '.join(unaligned)} of {well} {verb} not aligned. Run Align rounds on {well}.",
                None,
            )
        anchor_path = io.label_path(self.exp, well, self.exp.anchor_round)
        if not anchor_path.exists():
            anchor = next((name for name, index, _ in rows if index == self.exp.anchor_round), "")
            return (
                {},
                {},
                f"No count: {well} has no segmentation for the anchor round {anchor}. Run Segment nuclei on {well}.",
                None,
            )

        cleaned = clear_border(imread(anchor_path))  # type: ignore[no-untyped-call]
        rings = make_rings(cleaned, RING_WIDTH, RING_GAP)
        cells = np.where(cleaned > 0, cleaned, rings)
        moved: dict[str, npt.NDArray[Any]] = {}
        saved_covered: dict[str, set[int]] = {}
        for name, index, _ in rows:
            try:
                masks = self._read_round_masks(well, round_table, name, finals=True)
            except ValueError as error:
                return {}, {}, f"No count: {error}", None
            moved[name] = cells if index == self.exp.anchor_round else move_to_round(cells, transforms[index])
            saved_covered[name] = _covered(moved[name], masks.finals.values())
        return moved, saved_covered, None, cleaned

    def _read_round_masks(
        self, well: str, round_table: pd.DataFrame, round_name: str, *, outlines: bool = True, finals: bool = False
    ) -> _Masks:
        rows = round_table[round_table["round_name"] == round_name]
        index = int(rows["round_index"].iloc[0])
        shapes = {
            str(signal): _image_shape(Path(self.exp.output_images) / well / str(file_name))
            for signal, file_name in zip(rows["signal"], rows["raw_file_name"], strict=True)
        }
        return _read_masks(
            io.mask_record_path(self.exp, well, index),
            io.mask_path(self.exp, well, index),
            round_name,
            shapes,
            outlines=outlines,
            finals=finals,
        )

    def _round_info(self, round_name: str) -> tuple[int, str]:
        rows = self.round_table[
            (self.round_table["round_name"] == round_name) & (self.round_table["is_align_channel"])
        ]
        if rows.empty:
            raise ValueError(f"{round_name} is not one of {self.well}'s rounds.")
        return int(rows["round_index"].iloc[0]), str(rows["signal"].iloc[0])

    def _round_paths(self, round_name: str) -> dict[str, Path]:
        rows = self.round_table[self.round_table["round_name"] == round_name]
        base_path = Path(self.exp.output_images) / self.well
        return {
            str(signal): base_path / str(file_name)
            for signal, file_name in zip(rows["signal"], rows["raw_file_name"], strict=True)
        }

    def _edited_channel(self) -> _Channel | None:
        if self.shown is None:
            return None
        return self.rounds[self.shown].channels.get(self.edited)

    def _on_active(self, _event: Any = None) -> None:
        if self._quiet or self.shown is None:
            return
        active = self.viewer.layers.selection.active
        if active is None:
            return
        if self.shapes is not None:
            if active is self.shapes:
                return
            QTimer.singleShot(0, self._drop_unused_shapes)
        channel = self._edited_channel()
        if channel is not None and active is not channel.artifacts:
            self._activate_edited()

    def _activate_edited(self) -> None:
        channel = self._edited_channel()
        if channel is None or channel.artifacts not in self.viewer.layers:
            return
        self._quiet = True
        try:
            self.viewer.layers.selection.active = channel.artifacts
        finally:
            self._quiet = False

    def _select_channel(self, signal: str) -> None:
        if self.shown is None or signal not in self.images or signal == self.edited:
            return
        self._flush_edits()
        self.edited = signal
        self.selection = []
        self._quiet = True
        try:
            for name, layer in self.images.items():
                layer.visible = name == signal
                self.grown[name].visible = name == signal
            for name, channel in self.rounds[self.shown].channels.items():
                channel.artifacts.visible = name == signal
        finally:
            self._quiet = False
        self._activate_edited()
        self._show_selection()
        self._show_values()
        self._show_image_controls()
        self._show_other_channels()
        self.prompt("Choose a tool, or paint.")

    def _show_image_controls(self) -> None:
        layer = self.images.get(self.edited)
        if layer is None:
            return
        low, high = (int(value) for value in layer.contrast_limits_range)
        with self.colormap_picker.changed.blocked():
            self.colormap_picker.value = self.colormaps.get(self.edited, IMAGE_COLORMAP)
        with self.contrast_slider.changed.blocked():
            self.contrast_slider.min = min(low, int(layer.contrast_limits[0]))
            self.contrast_slider.max = max(high, int(layer.contrast_limits[1]), low + 1)
            self.contrast_slider.value = tuple(int(value) for value in layer.contrast_limits)

    def _set_colormap(self, name: str) -> None:
        layer = self.images.get(self.edited)
        if layer is None:
            return
        self.colormaps[self.edited] = name
        layer.colormap = name

    def _set_contrast(self, limits: tuple[int, int]) -> None:
        layer = self.images.get(self.edited)
        low, high = limits
        if layer is not None and low < high:
            layer.contrast_limits = (low, high)

    def _show_cells_as(self, choice: str) -> None:
        self.cells.visible = choice != OFF
        if choice != OFF:
            _show_as(self.cells, choice, CELLS_OPACITY, CELLS_FILL_OPACITY)

    def _show_other_masks(self, shown: bool) -> None:
        self.other_channels.visible = shown
        self.other_rounds.visible = shown

    def _on_click(self, layer: Labels | Image, event: Any) -> Generator[None]:
        if layer.mode not in CLICK_MODES:
            return
        start = np.asarray(event.pos, dtype=float)
        yield
        while event.type == "mouse_move":
            if np.abs(np.asarray(event.pos, dtype=float) - start).max() > DRAG_PIXELS:
                return
            yield
        channel = self._edited_channel()
        if channel is None:
            return
        number = channel.artifacts.get_value(event.position, world=True)
        self.select_artifact(int(number or 0), add="Shift" in event.modifiers)

    def _clear_selection(self) -> None:
        self.selection = []
        self._show_selection()
        self._show_values()
        self.prompt("Choose a tool, or paint.")

    def _bind_clear(self, layer: Labels) -> None:
        if layer.mode in CLICK_MODES:
            layer.bind_key(KEY_CLEAR, lambda _layer: self._clear_selection(), overwrite=True)
        else:
            layer.bind_key(KEY_CLEAR, None, overwrite=True)

    def _show_selection(self) -> None:
        channel = self._edited_channel()
        if channel is None:
            return
        data = np.asarray(channel.artifacts.data)
        self.selection = [number for number in self.selection if number in channel.boxes]
        if not self.selection:
            if self.highlight.data.shape != (1, 1):
                _show_readonly(self.highlight, np.zeros((1, 1), dtype=np.uint8))
            return
        shown = np.zeros(data.shape, dtype=np.uint8)
        for number in self.selection:
            box = channel.boxes[number]
            shown[box] |= data[box] == number
        _show_readonly(self.highlight, shown)

    def _show_values(self) -> None:
        channel = self._edited_channel()
        if channel is None:
            return
        spread, pad = channel.values[self.selection[0]] if self.selection else (channel.spread, channel.pad)
        for slider, value in ((self.spread_slider, spread), (self.pad_slider, pad)):
            with slider.changed.blocked():
                slider.value = value


def _round_rows(round_table: pd.DataFrame) -> list[tuple[str, int, str]]:
    rows = round_table[round_table["is_align_channel"]].sort_values(by="round_index")
    return [
        (str(name), int(index), str(signal))
        for name, index, signal in zip(
            rows["round_name"].tolist(), rows["round_index"].tolist(), rows["signal"].tolist(), strict=True
        )
    ]


def _aligned(transforms: npt.NDArray[np.float64], index: int) -> bool:
    return index < len(transforms) and not bool(np.isnan(transforms[index]).any())


def _pack(mask: npt.NDArray[np.bool_]) -> Packed:
    return np.packbits(mask, axis=None), mask.shape


def _unpack(packed: Packed) -> npt.NDArray[np.bool_]:
    bits, shape = packed
    return np.unpackbits(bits, count=int(np.prod(shape))).reshape(shape).view(np.bool_)


def _and_list(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def _image_shape(path: Path) -> tuple[int, ...]:
    with TiffFile(path) as tiff:
        return tuple(tiff.series[0].shape)


def _read_masks(
    record_path: Path,
    mask_path: Path,
    round_name: str,
    shapes: dict[str, tuple[int, ...]],
    *,
    outlines: bool,
    finals: bool,
) -> _Masks:
    refused = f"{round_name}'s masks can't be used:"
    channel_values = dict.fromkeys(shapes, (0, 0))
    artifact_values: dict[str, Values] = {signal: {} for signal in shapes}
    min_size = MIN_SIZE_START
    if record_path.exists():
        try:
            record = json.loads(record_path.read_text(encoding="utf-8"))
            if not isinstance(record["edited"], bool):
                raise TypeError(record["edited"])
            min_size = _min_size(record.get("min_size", MIN_SIZE_START))
            masks = record.get("masks", {})
            for signal in shapes:
                entry = masks.get(signal, {})
                channel_values[signal] = (int(entry.get("spread", 0)), int(entry.get("pad", 0)))
                artifact_values[signal] = {
                    int(number): (int(saved["spread"]), int(saved["pad"]))
                    for number, saved in entry.get("artifacts", {}).items()
                }
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
            raise ValueError(f"{refused} the mask record can't be read.") from error

    outline_arrays = {signal: np.zeros(shape, dtype=np.uint16) for signal, shape in shapes.items()}
    final_arrays = {signal: np.zeros(shape, dtype=np.bool_) for signal, shape in shapes.items()}
    if mask_path.exists() and (outlines or finals):
        with np.load(mask_path) as fh:
            for signal, shape in shapes.items():
                wanted = [
                    ("outlines_", outlines, "outlines", "outlines are"),
                    ("final_", finals, "final mask", "final mask is"),
                ]
                for prefix, read, what, subject in wanted:
                    if not read:
                        continue
                    key = f"{prefix}{signal}"
                    if key not in fh.files:
                        raise ValueError(f"{refused} the masks file has no {what} for {signal}.")
                    array = fh[key]
                    if array.shape != shape:
                        raise ValueError(
                            f"{refused} the {signal} {subject} {array.shape[0]} x {array.shape[1]} "
                            f"and the images {shape[0]} x {shape[1]}."
                        )
                    if prefix == "outlines_":
                        outline_arrays[signal] = array.astype(np.uint16, copy=False)
                    else:
                        final_arrays[signal] = array.astype(np.bool_, copy=False)
    return _Masks(
        outlines=outline_arrays,
        finals=final_arrays,
        channel_values=channel_values,
        artifact_values=artifact_values,
        min_size=min_size,
    )


def _min_size(value: Any) -> int:
    whole = isinstance(value, int) or (isinstance(value, float) and value.is_integer())
    if isinstance(value, bool) or not whole or not MIN_SIZE_RANGE[0] <= value <= MIN_SIZE_RANGE[1]:
        raise ValueError(value)
    return int(value)


def _put_back(path: Path, previous: bytes | None) -> None:
    if previous is None:
        path.unlink(missing_ok=True)
        return
    with io.atomic_write(path) as partial:
        partial.write_bytes(previous)


def _present(data: npt.NDArray[Any]) -> set[int]:
    return {number for number, box in enumerate(ndi.find_objects(np.asarray(data)), start=1) if box is not None}


def _sync_values(channel: _Channel) -> None:
    for number in _present(channel.artifacts.data):
        channel.values.setdefault(number, (0, 0))


def _boxes(data: npt.NDArray[Any]) -> dict[int, Box]:
    return {number: (box[0], box[1]) for number, box in enumerate(ndi.find_objects(np.asarray(data)), start=1) if box}


def _track(channel: _Channel, data: npt.NDArray[Any], item: list[Any]) -> set[int]:
    numbers: set[int] = set()
    boxes: list[Box] = []
    for atom in item:
        if hasattr(atom, "slice_key"):
            row_slice, col_slice = atom.slice_key[-2:]
            boxes.append((slice(row_slice.start, row_slice.stop), slice(col_slice.start, col_slice.stop)))
            numbers.update(int(number) for number in np.unique(np.asarray(atom.old_values)))
            numbers.add(int(atom.new_value))
        else:
            indices, olds, new = atom
            rows, cols = np.asarray(indices[-2]), np.asarray(indices[-1])
            if rows.size == 0:
                continue
            boxes.append((slice(int(rows.min()), int(rows.max()) + 1), slice(int(cols.min()), int(cols.max()) + 1)))
            numbers.update(int(number) for number in np.unique(np.asarray(olds)))
            numbers.update(int(number) for number in np.unique(np.asarray(new)))
    numbers.discard(0)
    if not boxes:
        return set()
    region = _union_box(boxes)
    for number in numbers:
        old = channel.boxes.get(number)
        search = region if old is None else _union_box([old, region])
        found = data[search] == number
        if not found.any():
            channel.boxes.pop(number, None)
            continue
        rows = np.flatnonzero(found.any(axis=1))
        cols = np.flatnonzero(found.any(axis=0))
        top, left = search[0].start, search[1].start
        channel.boxes[number] = (
            slice(top + int(rows[0]), top + int(rows[-1]) + 1),
            slice(left + int(cols[0]), left + int(cols[-1]) + 1),
        )
        channel.values.setdefault(number, (0, 0))
    return numbers


def _whole(shape: tuple[int, ...]) -> Box:
    return (slice(0, shape[0]), slice(0, shape[1]))


def _widen(box: Box, margin: int, shape: tuple[int, ...]) -> Box:
    return (
        slice(max(box[0].start - margin, 0), min(box[0].stop + margin, shape[0])),
        slice(max(box[1].start - margin, 0), min(box[1].stop + margin, shape[1])),
    )


def _union_box(boxes: list[Box]) -> Box:
    return (
        slice(min(box[0].start for box in boxes), max(box[0].stop for box in boxes)),
        slice(min(box[1].start for box in boxes), max(box[1].stop for box in boxes)),
    )


def _overlap(first: Box, second: Box) -> Box | None:
    rows = slice(max(first[0].start, second[0].start), min(first[0].stop, second[0].stop))
    cols = slice(max(first[1].start, second[1].start), min(first[1].stop, second[1].stop))
    if rows.start >= rows.stop or cols.start >= cols.stop:
        return None
    return rows, cols


def _relative(inner: Box, outer: Box) -> Box:
    return (
        slice(inner[0].start - outer[0].start, inner[0].stop - outer[0].start),
        slice(inner[1].start - outer[1].start, inner[1].stop - outer[1].start),
    )


def _grow_artifact(
    data: npt.NDArray[Any],
    number: int,
    box: Box,
    excess: npt.NDArray[np.float32],
    noise: float,
    values: tuple[int, int],
    min_size: int,
) -> Piece | None:
    if int(np.count_nonzero(data[box] == number)) < min_size:
        return None
    spread, pad = values
    grown = box
    reached: Piece | None = None
    if spread > 0:
        widened = _widen(box, 1, data.shape)
        dilated = ndi.binary_dilation(data[widened] == number)
        threshold = (7 - spread) * noise
        seed = dilated & (excess[widened] > threshold)
        if seed.any():
            reached = _components(excess, threshold, widened, seed)
            grown = _union_box([box, reached[0]])
    final_box = _widen(grown, pad, data.shape)
    mask = data[final_box] == number
    if reached is not None:
        mask[_relative(reached[0], final_box)] |= reached[1]
    if pad > 0:
        mask = ndi.binary_dilation(mask, iterations=pad)
    return final_box, mask


def _components(
    excess: npt.NDArray[np.float32], threshold: float, seed_box: Box, seed: npt.NDArray[np.bool_]
) -> Piece:
    margin = 64
    while True:
        window = _widen(seed_box, margin, excess.shape)
        bright = np.ascontiguousarray(excess[window] > threshold)
        _, labels = cv2.connectedComponents(bright.view(np.uint8), connectivity=4, ltype=cv2.CV_32S)
        hit = np.unique(labels[_relative(seed_box, window)][seed])
        component = np.isin(labels, hit[hit != 0])
        rows = np.flatnonzero(component.any(axis=1))
        cols = np.flatnonzero(component.any(axis=0))
        height, width = component.shape
        touches = (
            (rows[0] == 0 and window[0].start > 0)
            or (rows[-1] == height - 1 and window[0].stop < excess.shape[0])
            or (cols[0] == 0 and window[1].start > 0)
            or (cols[-1] == width - 1 and window[1].stop < excess.shape[1])
        )
        if not touches:
            tight = (slice(int(rows[0]), int(rows[-1]) + 1), slice(int(cols[0]), int(cols[-1]) + 1))
            top, left = window[0].start, window[1].start
            return (
                (slice(top + tight[0].start, top + tight[0].stop), slice(left + tight[1].start, left + tight[1].stop)),
                component[tight],
            )
        margin *= 4


def _outline_into(outline: npt.NDArray[np.uint8], final: npt.NDArray[np.bool_], region: Box) -> Box:
    inner = _widen(region, OUTLINE_WIDTH, final.shape)
    outer = _widen(inner, OUTLINE_WIDTH, final.shape)
    outline[inner] = _outline(np.ascontiguousarray(final[outer]))[_relative(inner, outer)]
    return inner


def _bounds(rows: npt.NDArray[np.intp], cols: npt.NDArray[np.intp]) -> Box:
    return (slice(int(rows.min()), int(rows.max()) + 1), slice(int(cols.min()), int(cols.max()) + 1))


def _show_region(layer: Labels, region: Box) -> None:
    layer._slice.image.view[region] = layer._raw_to_displayed(layer._slice.image.raw, data_slice=region)
    layer._accumulate_updated_slice(region)
    layer._partial_labels_refresh()


def _stroke_of(
    item: list[Any], data: npt.NDArray[Any]
) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], npt.NDArray[Any], int] | None:
    labels: set[int] = set()
    pieces: list[tuple[npt.NDArray[np.intp], npt.NDArray[np.intp], npt.NDArray[Any]]] = []
    for atom in item:
        if hasattr(atom, "slice_key"):
            row_slice, col_slice = atom.slice_key[-2:]
            shape = (row_slice.stop - row_slice.start, col_slice.stop - col_slice.start)
            if atom.mask is None:
                rows, cols = np.nonzero(np.ones(shape, dtype=bool))
                olds = np.asarray(atom.old_values).reshape(shape)[rows, cols]
            else:
                rows, cols = np.nonzero(np.asarray(atom.mask).reshape(shape))
                olds = np.asarray(atom.old_values).ravel()
            pieces.append((rows + row_slice.start, cols + col_slice.start, olds))
            labels.add(int(atom.new_value))
        else:
            indices, olds, new = atom
            labels.update(int(value) for value in np.unique(np.asarray(new)))
            pieces.append((np.asarray(indices[-2]), np.asarray(indices[-1]), np.asarray(olds).ravel()))
    if len(labels) != 1 or not pieces:
        return None
    label = labels.pop()
    if label == 0:
        return None
    rows = np.concatenate([piece[0] for piece in pieces])
    cols = np.concatenate([piece[1] for piece in pieces])
    olds = np.concatenate([piece[2] for piece in pieces])
    _, first = np.unique(rows * data.shape[1] + cols, return_index=True)
    rows, cols, olds = rows[first], cols[first], olds[first]
    kept = data[rows, cols] == label
    if not kept.any():
        return None
    return rows[kept], cols[kept], olds[kept], label


def _touched(
    data: npt.NDArray[Any], rows: npt.NDArray[np.intp], cols: npt.NDArray[np.intp], before: npt.NDArray[Any]
) -> set[int]:
    top, left = max(int(rows.min()) - 1, 0), max(int(cols.min()) - 1, 0)
    bottom, right = min(int(rows.max()) + 2, data.shape[0]), min(int(cols.max()) + 2, data.shape[1])
    stroke = np.zeros((bottom - top, right - left), dtype=bool)
    stroke[rows - top, cols - left] = True
    ring = ndi.binary_dilation(stroke, structure=np.ones((3, 3), dtype=bool)) & ~stroke
    touched = {int(number) for number in np.unique(data[top:bottom, left:right][ring])}
    touched |= {int(number) for number in np.unique(before)}
    touched.discard(0)
    return touched


def _with_defaults(channel: _Channel) -> defaultdict[int, tuple[int, int]]:
    spread, pad = channel.spread, channel.pad
    return defaultdict(lambda: (spread, pad), channel.values)


def _covered(cells: npt.NDArray[Any], masks: Iterable[npt.NDArray[np.bool_]]) -> set[int]:
    union = None
    for mask in masks:
        if not mask.any():
            continue
        union = mask.copy() if union is None else union | mask
    if union is None:
        return set()
    return {int(number) for number in np.unique(cells[union]) if number != 0}


def _show_readonly(layer: Labels, data: npt.NDArray[Any]) -> None:
    layer.data = data
    layer.editable = False


def _outline(mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.uint8]:
    filled = mask.view(np.uint8)
    inner = cv2.erode(filled, np.ones((3, 3), dtype=np.uint8), iterations=OUTLINE_WIDTH)
    outline: npt.NDArray[np.uint8] = filled & ~inner.astype(bool)
    return outline


def _fit_prompt(signal: str, fitted: list[int], emptied: list[int]) -> str:
    sentences = []
    if fitted:
        sentences.append(f"Fitted {_artifact_list(fitted)} in {signal} to the signal.")
    if emptied:
        where = "" if fitted else f" in {signal}"
        verb = "has" if len(emptied) == 1 else "have"
        state = "is" if len(emptied) == 1 else "are"
        sentences.append(
            f"{_artifact_list(emptied).capitalize()}{where} {verb} no pixel above the local background "
            f"and {state} unchanged."
        )
    return " ".join(sentences)


def _artifact_list(numbers: list[int]) -> str:
    listed = ", ".join(f"{number:,}" for number in numbers)
    return f"artifact {listed}" if len(numbers) == 1 else f"artifacts {listed}"
