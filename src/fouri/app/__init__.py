"""The 4i pipeline app, shown in a native window or in a browser tab.

`main`, the entry point of the `fouri-pipeline` launcher, starts the app. `main` imports NiceGUI
after setting `NICEGUI_STORAGE_PATH` to the directory `storage_dir` returns.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from fouri.app.shortcuts import icon_file
from fouri.io import app_data_dir

ICON = Path(__file__).resolve().parent / "icons" / "fouri-pipeline.png"


def storage_dir() -> Path:
    """Return NiceGUI's storage directory, `nicegui` in `fouri.io.app_data_dir`."""
    return app_data_dir() / "nicegui"


def main(argv: Sequence[str] | None = None) -> None:
    """Start the app in a native window, or with `--browser` in a browser tab (`127.0.0.1:8080`)."""
    parser = argparse.ArgumentParser(prog="fouri-pipeline", description="The Purvis lab 4i pipeline app.")
    parser.add_argument("--browser", action="store_true", help="open in a browser tab instead of a window")
    args = parser.parse_args(argv)

    # NiceGUI reads the storage folder when it is imported, and creates only the path's last folder
    folder = storage_dir()
    folder.mkdir(parents=True, exist_ok=True)
    os.environ["NICEGUI_STORAGE_PATH"] = str(folder)

    from nicegui import app, ui

    from fouri.app import pages  # noqa: F401
    from fouri.app.state import POLL_SECONDS, STATE, find_gpu, find_update, poll_run, reopen_last, stop_run
    from fouri.app.updates import OUTCOME_NAME, read_outcome

    STATE.outcome = read_outcome(app_data_dir() / OUTCOME_NAME)
    app.on_startup(reopen_last)
    app.on_startup(find_gpu)  # NiceGUI runs it in the background, so pages open while the check goes on
    app.on_startup(find_update)
    # the app follows the run whichever page is open; quitting stops it and keeps finished wells
    app.timer(POLL_SECONDS, poll_run)
    app.on_shutdown(stop_run)

    favicon = icon_file() if sys.platform == "win32" else ICON

    # only this PC can reach the app, not the rest of the network
    if args.browser:
        ui.run(title="4i pipeline", dark=False, reload=False, host="127.0.0.1", port=8080, favicon=favicon)
    else:
        app.native.window_args["confirm_close"] = True  # the window asks before it closes
        if sys.platform == "linux":
            app.native.start_args["icon"] = str(ICON)
        ui.run(
            title="4i pipeline",
            dark=False,
            reload=False,
            host="127.0.0.1",
            native=True,
            window_size=(1400, 900),
            favicon=favicon,
        )
