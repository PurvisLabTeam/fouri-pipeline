"""Switched-on filter and label rules, the cells kept by the filters, and the Saves of the rules.

`switched_on_filters` and `switched_on_labels` list the names of the saved rules switched on in the
app (`use` true). `kept_cells` returns whether each cell is shown on the cell pages, and the message
refusing the filters. A cell is shown when not covered by an artifact mask in any channel and kept
by every switched-on filter. When the saved filters cannot be read or a filter cannot be applied,
the filters are left out and the message is `CANT_READ` or `CANT_APPLY`. The mask is None when no
cell is covered and no filter is applied. `save_filters` and `save_labels` write the rules under
`app.filters` and `app.labels` through `fouri.app.state.save_app_value` and return the experiment
opened again. The rules are in the formats given in the module `Notes` of `fouri.filters` and
`fouri.labels`.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from fouri.app.cells import Cells, blank_as_missing
from fouri.app.state import save_app_value
from fouri.config import Experiment
from fouri.filters import apply_filters, keep, saved_filters
from fouri.labels import saved_labels

CANT_READ = "Filters not applied: the saved filters can't be read."
CANT_APPLY = 'Filters not applied: the filter "{name}" can\'t be applied. {reason}'


def switched_on_filters(exp: Experiment) -> list[str]:
    """List the names of the switched-on filters, raising `ValueError` for a name saved twice."""
    return [str(rule.get("name")) for rule in saved_filters(exp) if rule.get("use") is True]


def filter_table(table: pd.DataFrame) -> pd.DataFrame:
    """Return the cell table with each `BLANK` sample ID replaced by a missing value."""
    if "sample_ID" not in table.columns:
        return table
    return table.assign(sample_ID=blank_as_missing(table["sample_ID"]))


def kept_cells(cells: Cells, exp: Experiment) -> tuple[pd.Series | None, str | None]:
    """Return whether each cell is uncovered and kept by the switched-on filters, and a refusal."""
    covered = cells.covered
    any_covered = bool(covered.any())
    uncovered_only = ~covered if any_covered else None
    try:
        names = set(switched_on_filters(exp))
    except ValueError:
        return uncovered_only, CANT_READ
    if not names:
        return uncovered_only, None
    rules = [rule for rule in saved_filters(exp) if str(rule.get("name")) in names]
    table = filter_table(cells.table[~covered] if any_covered else cells.table)
    try:
        included, _ = apply_filters(table, rules)
    except (ValueError, TypeError):
        for rule in rules:
            try:
                keep(table, rule)
            except (ValueError, TypeError) as error:
                return uncovered_only, CANT_APPLY.format(name=rule.get("name"), reason=error)
        raise
    return included.reindex(cells.table.index, fill_value=False), None


def _save_app_key(exp: Experiment, key: str, rules: Sequence[Mapping[str, Any]]) -> Experiment:
    return save_app_value(exp, key, [dict(rule) for rule in rules])


def save_filters(exp: Experiment, rules: Sequence[Mapping[str, Any]]) -> Experiment:
    """Save the filters under `app.filters`, raising `ValueError` if `app` is not a dict or null."""
    return _save_app_key(exp, "filters", rules)


def switched_on_labels(exp: Experiment) -> list[str]:
    """List the names of the switched-on labels, raising `ValueError` for a name saved twice."""
    return [str(label.get("column")) for label in saved_labels(exp) if label.get("use") is True]


def save_labels(exp: Experiment, labels: Sequence[Mapping[str, Any]]) -> Experiment:
    """Save the labels under `app.labels`, raising `ValueError` if `app` is not a dict or null."""
    return _save_app_key(exp, "labels", labels)
