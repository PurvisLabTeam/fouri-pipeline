"""Reading, selection, and application of the label rules saved in `experiment.json`.

`saved_labels` reads the saved label rules. `named_labels` selects saved label rules by name.
`label_cells` assigns each cell of a cell table to a class of a single label rule. `apply_labels`
checks every label rule, then applies each rule to a cell table.

Notes
-----
The label rules are saved in `experiment.json` as a list under `app.labels`. Each label rule is a
dict with the keys:

- `column`: the label's name, and the name of the column the label becomes in the cell table.
- `use`: whether the label is switched on in the app. Not read when a label is applied.
- `rule`: the kind of rule, a `LabelRule` value.

A `threshold` rule also has:

- `feature`: the name of the column whose values are split.
- `cutoffs`: one or two cut-offs, in the feature's units.
- `classes`: the class names, one more than the cut-offs, in order from the lowest values to the
  highest.
- `set_on_samples` and `sds`: the sample IDs and the number of standard deviations used in the app
  to set the cut-offs. Not read when a label is applied.

A `gates` rule also has:

- `x` and `y`: the names of the columns on the two axes.
- `gates`: a list of dicts with `class`, `shape`, and `points` keys. `shape` is `rectangle` or
  `freehand`. `points` is a list of `[x, y]` pairs in the features' units: two opposite corners for
  a `rectangle`, three or more outline points for a `freehand` gate.
- `x_log10` and `y_log10`: whether each axis is drawn on a log10 scale in the app. The points are
  in the features' units on either scale. Not read when a label is applied.

Either kind of rule may also have:

- `cells_per_well`: the number of cells drawn from each well for the threshold's histogram or the
  gates' scatter plot in the app (`fouri.features.stratified_rows`). Not read when a label is
  applied. The app opens a rule without the key at `fouri.features.DEFAULT_CELLS_PER_WELL`.

A list of two label rules:

    [{"column": "EdU state", "use": true, "rule": "threshold", "feature": "R1_EdU_nuc_mean",
      "cutoffs": [850.0], "classes": ["EdU-", "EdU+"], "set_on_samples": [1, 2], "sds": 3.0,
      "cells_per_well": 2000},
     {"column": "phase", "use": false, "rule": "gates", "x": "R0_DNA_total_nuc_protein",
      "y": "R1_EdU_nuc_mean", "x_log10": false, "y_log10": true, "cells_per_well": 2000,
      "gates": [{"class": "G1", "shape": "rectangle", "points": [[2.1e6, 120.0], [3.9e6, 600.0]]}]}]
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from matplotlib.path import Path as PolygonPath

from fouri.config import Experiment
from fouri.features import threshold_labels


class LabelRule(StrEnum):
    """Kinds of label rule, as saved under `rule` in a label rule.

    Attributes
    ----------
    THRESHOLD : , default="threshold"
        Classes split by one or two cut-offs on the values of a single feature.
    GATES : , default="gates"
        Classes defined by gates drawn on the values of two features.
    """

    THRESHOLD = "threshold"
    GATES = "gates"

    @property
    def fields(self) -> list[str]:
        """The keys required in a label rule of the kind, besides `column` and `rule`."""
        match self:
            case LabelRule.THRESHOLD:
                return ["feature", "cutoffs", "classes"]
            case LabelRule.GATES:
                return ["x", "y", "gates"]

    @property
    def columns(self) -> list[str]:
        """The keys of a label rule of the kind that name a column of the cell table."""
        match self:
            case LabelRule.THRESHOLD:
                return ["feature"]
            case LabelRule.GATES:
                return ["x", "y"]


def saved_labels(exp: Experiment) -> list[dict[str, Any]]:
    """Read the label rules saved under `app.labels` in the config.

    Parameters
    ----------
    exp : Experiment
        The Experiment that holds the config.

    Returns
    -------
    list[dict[str, Any]]
        The label rules, in saved order, as held in `Experiment.config`. Empty if `app.labels` is
        missing or null.

    Raises
    ------
    ValueError
        If two label rules have the same `column`. The message names each duplicated name.

    Notes
    -----
    The format of a label rule is given in the module's `Notes`. The label rules are neither copied
    nor checked. `label_cells` checks a rule when applying the rule.
    """
    labels: list[dict[str, Any]] | None = exp.config.get("app", {}).get("labels")
    if labels is None:
        return []
    names = [str(label.get("column")) for label in labels]
    duplicate_names = [name for name, count in Counter(names).items() if count > 1]
    if duplicate_names:
        raise ValueError(
            "The following column names are duplicated. Rename them so that each label has a unique name: "
            f"{', '.join(duplicate_names)}"
        )
    return labels


def named_labels(exp: Experiment, names: Sequence[str]) -> list[dict[str, Any]]:
    """Return the saved label rules with the given names, in the order of `names`.

    With `names` empty, the saved label rules are not read. `saved_labels` raises `ValueError` if
    two saved label rules have the same `column`.

    Parameters
    ----------
    exp : Experiment
        The Experiment that holds the config.
    names : Sequence[str]
        The names of the labels, each the `column` of a saved label rule.

    Returns
    -------
    list[dict[str, Any]]
        The label rules named. Empty if `names` is empty.

    Raises
    ------
    ValueError
        If a name is not the `column` of a saved label rule. The message names the labels not found
        and the saved labels.

    Notes
    -----
    A name listed multiple times gives the label rule multiple times.
    """
    if len(names) == 0:
        return []
    labels_dict = {str(label.get("column")): label for label in saved_labels(exp)}
    not_found = [col for col in names if col not in labels_dict]
    if not_found:
        raise ValueError(
            f"Could not find the following saved column(s): {', '.join(not_found)}. "
            f"The saved column(s) are: {', '.join(map(str, labels_dict.keys()))}."
        )
    return [labels_dict[name] for name in names]


def label_cells(table: pd.DataFrame, rule: Mapping[str, Any]) -> pd.Categorical:
    """Assign each cell of a cell table to a class of a label rule.

    A threshold rule splits the values of `feature` by the cut-offs, as in `threshold_labels`. The
    gates of a gates rule are tried in saved order. A cell is in the class of the first gate that
    contains the cell's `x` and `y` values. A rectangle gate contains the cells between the gate's
    two corners on both axes, the bounds included. A freehand gate contains the cells inside the
    gate's outline, as found by matplotlib's `Path.contains_points`. Gates with the same class name
    form one class. A cell with a NaN or infinite value in a column named by the rule is in no
    class.

    The rule is checked before the cells are assigned. A rule is refused with `ValueError` for one
    of the following. The message names the label, except for a missing `column`.

    - A missing or null `column`, or a missing `rule`.
    - A `rule` that is not a `LabelRule` value.
    - A missing key of the kind's `LabelRule.fields`.
    - A column named by the rule that `table` does not have.
    - A threshold rule without 1 or 2 cut-offs, or without one more class than cut-offs.
    - A gates rule with an empty list of gates.
    - A gate without `class`, `shape`, or `points`.
    - A `shape` other than `rectangle` or `freehand`.
    - A rectangle gate without exactly 2 points, or a freehand gate with fewer than 3 points.
    - A point that is not a pair of finite numbers.

    Parameters
    ----------
    table : pd.DataFrame
        The cell table, one row per cell.
    rule : Mapping[str, Any]
        The label rule, in the format given in the module's `Notes`.

    Returns
    -------
    pd.Categorical
        The class of each cell, in the row order of `table`. The categories are the rule's class
        names in saved order, including the classes that do not have any cell. A cell in no class
        is missing.
    """
    rule_kind = _check_rule(table, rule)
    if rule_kind is LabelRule.THRESHOLD:
        return threshold_labels(table[rule["feature"]], cutoffs=rule["cutoffs"], classes=rule["classes"])
    x = table[str(rule["x"])].to_numpy(dtype=float)
    y = table[str(rule["y"])].to_numpy(dtype=float)
    is_finite = np.isfinite(x) & np.isfinite(y)

    result = np.full(len(table), None, dtype=object)

    gates = rule["gates"]
    classes = []
    for gate in gates:
        gate_class = gate["class"]
        if gate_class not in classes:
            classes.append(gate_class)

        shape = gate["shape"]
        points = gate["points"]
        gated = _gate_rect(x, y, points) if shape == "rectangle" else _gate_freehand(x, y, points)
        result_at = gated & is_finite & pd.isna(result)
        result[result_at] = gate_class

    return pd.Categorical(result, categories=classes)


def _gate_rect(
    x: npt.NDArray[np.float64], y: npt.NDArray[np.float64], points: list[list[float]]
) -> npt.NDArray[np.bool]:
    xs = (min(point[0] for point in points), max(point[0] for point in points))
    ys = (min(point[1] for point in points), max(point[1] for point in points))
    return ((x >= xs[0]) & (x <= xs[1])) & ((y >= ys[0]) & (y <= ys[1]))


def _gate_freehand(
    x: npt.NDArray[np.float64], y: npt.NDArray[np.float64], points: list[list[float]]
) -> npt.NDArray[np.bool]:
    path = PolygonPath(points)
    arr = np.column_stack((x, y))
    return path.contains_points(arr)


_CANT_APPLY = "Label '{label}' cannot be applied: "


def _check_rule(table: pd.DataFrame, rule: Mapping[str, Any]) -> LabelRule:
    label = rule.get("column")
    if label is None:
        raise ValueError("A saved label can't be applied because it has no name.")
    for key in ("column", "rule"):
        if key not in rule:
            raise ValueError(f"The label '{label}' can't be applied. It does not have a {key} key.")
    try:
        kind = LabelRule(rule["rule"])
    except ValueError as e:
        raise ValueError(
            f"The label '{label}' can't be applied: {rule['rule']} is not one of {', '.join(r for r in LabelRule)}."
        ) from e

    for key in kind.fields:
        if key not in rule:
            raise ValueError(f"The label '{label}' can't be applied: it has no {key}.")

    for key in kind.columns:
        col = rule[key]
        if col not in table.columns:
            raise ValueError(
                f"The label '{label}' uses '{col}', which is not in the cell table. Check the derived "
                "features on the Experiment page or switch the label off."
            )

    match kind:
        case LabelRule.THRESHOLD:
            _check_threshold(label, rule["cutoffs"], rule["classes"])
        case LabelRule.GATES:
            _check_gates(label, rule["gates"])

    return kind


def _check_threshold(column: str, cutoffs: list[float], classes: list[str]) -> None:
    prefix = _CANT_APPLY.format(label=column)
    n_cutoffs = len(cutoffs)
    n_classes = len(classes)
    if n_cutoffs not in (1, 2):
        raise ValueError(prefix + f"it has {n_cutoffs} cutoffs, but it must have 1 or 2.")
    required = n_cutoffs + 1
    if n_classes != required:
        raise ValueError(prefix + f"it has {n_classes} classes, but {n_cutoffs} cutoffs need {required}.")


def _check_gates(column: str, gates: list[Mapping[str, Any]]) -> None:
    prefix = _CANT_APPLY.format(label=column)
    if len(gates) == 0:
        raise ValueError(prefix + "its list of gates is empty.")
    for gate in gates:
        keys = set(gate.keys())
        required = {"class", "shape", "points"}
        missing = [str(s) for s in (required - keys)]
        if missing:
            raise ValueError(prefix + f"it is missing the following keys: {', '.join(missing)}.")
        shape = gate["shape"]
        points = gate["points"]
        n_points = len(points)
        if shape == "rectangle":
            if n_points != 2:
                raise ValueError(
                    prefix + f"it is a rectangle shape with an invalid number of points (got {n_points}, expected 2)."
                )
        elif shape == "freehand":
            if n_points < 3:
                raise ValueError(
                    prefix + f"it is a freehand shape with an invalid number of points "
                    f"(got {n_points}, expected >= 3)."
                )
        else:
            raise ValueError(prefix + f"it has an invalid shape: '{shape}'. It must be one of rectangle or freehand.")

        for point in points:
            message = prefix + "one of its gates has a point that is not an (x, y) pair."
            try:
                is_finite = np.isfinite(point)
            except TypeError:
                raise ValueError(message) from None
            if len(point) != 2 or not np.all(is_finite):
                raise ValueError(message)


def apply_labels(table: pd.DataFrame, rules: Sequence[Mapping[str, Any]]) -> dict[str, pd.Categorical]:
    """Check every label rule, then assign the cells of a cell table to the classes of each rule.

    Every rule is checked before the first rule is applied. A rule that `label_cells` refuses raises
    `ValueError`. `label_cells` assigns the cells for each rule.

    Parameters
    ----------
    table : pd.DataFrame
        The cell table, one row per cell.
    rules : Sequence[Mapping[str, Any]]
        The label rules, in the format given in the module's `Notes`.

    Returns
    -------
    dict[str, pd.Categorical]
        The class of each cell for each rule, keyed by the rule's `column`, in the order of `rules`.

    Raises
    ------
    ValueError
        If the `column` of a rule is a column of `table`. The message names the label.

    Notes
    -----
    `table` is not modified. Two rules with the same `column` are not refused. The later rule's
    classes are kept.
    """
    for rule in rules:
        _check_rule(table, rule)
        label = rule["column"]
        if label in table.columns:
            raise ValueError(
                f"The label '{label}' would replace a column in the cell table. Rename it on the Labels & gates page."
            )

    results = {}
    for rule in rules:
        label = str(rule["column"])
        results[label] = label_cells(table, rule)

    return results
