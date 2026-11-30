"""Command line that opens a napari editor on a well: `python -m fouri.viewers`.

`main` opens the editor named on the command line (a key of `EDITORS`) on the well given by
`--well`, at the round given by `--round` when present, and waits until the window closes. The exit
code is 0 when the window closes and 2 for an unknown editor or a well not in the experiment. An
error while loading the experiment or opening the editor (e.g., a missing `experiment.json`) ends
the program with exit code 1.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import napari

from fouri.config import load_config
from fouri.viewers.alignment import AlignmentViewer
from fouri.viewers.artifacts import ArtifactViewer
from fouri.viewers.base import BaseViewer
from fouri.viewers.segmentation import SegmentationViewer

EDITORS: dict[str, type[BaseViewer]] = {
    "alignment": AlignmentViewer,
    "segmentation": SegmentationViewer,
    "artifacts": ArtifactViewer,
}


def main(argv: Sequence[str] | None = None) -> int:
    """Open the editor named in `argv` and return 0 once closed, raising `SystemExit` if refused."""
    parser = argparse.ArgumentParser(
        "python -m fouri.viewers", description="Open the napari viewers for the fouri steps"
    )
    parser.add_argument("editor", choices=EDITORS.keys())
    parser.add_argument("--config", help="The experiment's experiment.json file", required=True)
    parser.add_argument("--well", required=True)
    parser.add_argument("--round", required=False)

    args = parser.parse_args(argv)
    exp = load_config(Path(args.config), announce=False)
    try:
        wells = exp.choose_wells(args.well)
    except ValueError as e:
        parser.error(str(e))
    well = wells[0]
    EDITORS[args.editor](exp, well, args.round)
    napari.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
