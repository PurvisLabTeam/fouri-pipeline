"""The CUDA GPU check and the count of images to segment, for Segment nuclei.

`check_gpu` returns the name of the CUDA GPU found by `fouri.segment.gpu_name` in a subprocess. The
app process does not import PyTorch. `images_to_segment` returns the number of images Segment nuclei
would segment.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from collections.abc import Sequence
from typing import Any

from fouri.config import Experiment
from fouri.io import label_path, original_label_path
from fouri.status import Step, step_status

# prints the GPU's name, or an empty line when PyTorch finds none
GPU_PROGRAM = "from fouri.segment import gpu_name; print(gpu_name() or '')"


def _no_window() -> dict[str, Any]:
    """Return how to start the check so that, on Windows, it opens no console window."""
    if sys.platform == "win32":
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {}


async def check_gpu(command: Sequence[str] | None = None) -> str | None:
    """Return the CUDA GPU's name found in a subprocess, or None for no GPU or a failed check."""
    argv = list(command) if command is not None else [sys.executable, "-c", GPU_PROGRAM]
    environment = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    try:
        process = await asyncio.create_subprocess_exec(
            *argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env=environment,
            **_no_window(),
        )
    except (OSError, NotImplementedError):  # no such program, or an event loop that can't start one
        return None
    try:
        output, _ = await process.communicate()
    except asyncio.CancelledError:  # the app is closing: don't leave the check running
        process.kill()
        raise
    if process.returncode != 0:
        return None
    # the name is the last line printed; anything PyTorch printed before it is ignored
    lines = output.decode("utf-8", errors="replace").splitlines()
    name = lines[-1].strip() if lines else ""
    return name or None


def images_to_segment(exp: Experiment, wells: Sequence[str], *, overwrite: bool) -> int:
    """Return the number of images Segment nuclei would segment, hand-edited rounds excluded."""
    if not wells:
        return 0
    status = step_status(exp, Step.SEGMENT, wells)
    return sum(
        not original_label_path(exp, well, round_index).exists()
        and (overwrite or not label_path(exp, well, round_index).exists())
        for well, state in status.items()
        for round_index in range(state.total)
    )
