"""The app's pages, one module per page.

Importing the package registers each page's address (e.g., `/status`) with NiceGUI's `ui.page`.
"""

from fouri.app.pages import (
    batch,
    embedding,
    experiment,
    explore,
    export,
    filters,
    history,
    labels,
    models,
    review,
    run,
    status,
)

__all__ = [
    "batch",
    "embedding",
    "experiment",
    "explore",
    "export",
    "filters",
    "history",
    "labels",
    "models",
    "review",
    "run",
    "status",
]
