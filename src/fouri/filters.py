"""Filter rules saved in `experiment.json`, and the cells kept by each rule.

`saved_filters` returns the saved filter rules. `named_filters` returns the saved filter rules with
the given names. `keep` computes the cells kept by a single rule. `apply_filters` computes the cells
kept by every rule of a list, the `included` column of Build cell table.

Notes
-----
The saved filter rules are the list under `app.filters` in `experiment.json`, written by the app's
Filters page. Each rule is a dict with the keys:

- `name`: the rule's name. Must be unique among the saved filter rules.
- `use`: whether the rule is switched on in the app. Not read by this module.
- `rule`: the kind of rule, a `FilterRule` value.
- `feature`: the cell table column compared with the bounds (e.g., `R0_DNA_total_nuc_protein`).
- `low` and `high`: the bounds, as percentiles from 0 to 100 for `middle_percentiles` and in the
  feature's own values for `between`.
- `sds`: the number of robust SDs for `robust_sd`.
- `per_sample`: true to compute the bounds of each sample (`sample_ID`) from the sample's own
  cells. False if absent.

A saved filter rule:

    {"name": "DNA content", "use": true, "rule": "middle_percentiles",
     "feature": "R0_DNA_total_nuc_protein", "low": 1, "high": 99, "per_sample": false}
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from enum import StrEnum
from typing import Any, assert_never, cast

import numpy as np
import pandas as pd

from fouri.config import Experiment
from fouri.stats import robust_location_scale


class FilterRule(StrEnum):
    """Kinds of filter rule, named by the `rule` key of a saved filter rule.

    Attributes
    ----------
    MIDDLE_PERCENTILES : , default="middle_percentiles"
        The cells from the `low` to the `high` percentile of the feature. `low` and `high` must be
        from 0 to 100, with `low` below `high`.
    ROBUST_SD : , default="robust_sd"
        The cells within `sds` robust SDs of the feature's median. `sds` must be above 0.
    BETWEEN : , default="between"
        The cells from `low` to `high` in the feature's own values. `low` must not be above `high`.
    """

    MIDDLE_PERCENTILES = "middle_percentiles"
    ROBUST_SD = "robust_sd"
    BETWEEN = "between"

    @property
    def fields(self) -> list[str]:
        """The keys a rule of this kind must have besides `name`, `rule`, and `feature`."""
        match self:
            case FilterRule.MIDDLE_PERCENTILES | FilterRule.BETWEEN:
                return ["low", "high"]
            case FilterRule.ROBUST_SD:
                return ["sds"]
            case _ as unhandled:
                assert_never(unhandled)


def saved_filters(exp: Experiment) -> list[dict[str, Any]]:
    """Return the filter rules saved in the experiment's config.

    Parameters
    ----------
    exp : Experiment
        The Experiment that holds the saved filter rules.

    Returns
    -------
    list[dict[str, Any]]
        The filter rules under `app.filters` in `Experiment.config`, in saved order. Empty if
        `app.filters` is missing or null.

    Raises
    ------
    ValueError
        If two saved filter rules have one name. The message names the duplicated names.

    Notes
    -----
    `experiment.json` is not read again. The returned list is the list held in `Experiment.config`,
    not a copy.
    """
    filters: list[dict[str, Any]] | None = exp.config.get("app", {}).get("filters")
    if filters is None:
        return []
    names = [str(f.get("name")) for f in filters]
    duplicate_names = [name for name, count in Counter(names).items() if count > 1]
    if duplicate_names:
        raise ValueError(
            "The following filter names are duplicated. Rename them so each rule has a unique name: "
            f"{', '.join(duplicate_names)}"
        )
    return filters


def named_filters(exp: Experiment, names: Sequence[str]) -> list[dict[str, Any]]:
    """Return the saved filter rules named in `names`.

    With `names` empty, returns an empty list without reading the saved filter rules. Otherwise
    reads the saved filter rules with `saved_filters`, which raises `ValueError` for two saved
    filter rules with one name.

    Parameters
    ----------
    exp : Experiment
        The Experiment that holds the saved filter rules.
    names : Sequence[str]
        The names of the filter rules.

    Returns
    -------
    list[dict[str, Any]]
        The saved filter rule of each name, in the order of `names`.

    Raises
    ------
    ValueError
        If a name is not the name of a saved filter rule. The message names the names not found and
        lists the saved names.

    Notes
    -----
    The rule of a name listed multiple times is returned multiple times.
    """
    if len(names) == 0:
        return []
    filters_dict = {f.get("name"): f for f in saved_filters(exp)}
    not_found = [name for name in names if name not in filters_dict]
    if not_found:
        raise ValueError(
            f"Could not find the following saved filter(s): {', '.join(not_found)}. "
            f"The saved filters are: {', '.join(map(str, filters_dict.keys()))}."
        )
    return [filters_dict[name] for name in names]


def keep(table: pd.DataFrame, rule: Mapping[str, Any]) -> pd.Series:
    """Return whether each cell of a cell table is kept by a single filter rule.

    The rule is checked first. `ValueError` is raised for a rule without a `name`, `rule`, or
    `feature` key, a `rule` that is not a `FilterRule` value, a rule without a key of
    `FilterRule.fields`, a `feature` that is not a column of `table`, or a `per_sample` rule while
    `table` does not have a `sample_ID` column or has an empty `sample_ID` value. `ValueError` is
    also raised for `middle_percentiles` bounds outside 0 to 100 or a `low` not below `high`, for a
    `between` rule with `low` above `high`, and for a `robust_sd` rule with `sds` not above 0.

    The bounds are computed from the finite values of every cell, or of the cells of each
    `sample_ID` separately when `per_sample` is true. `per_sample` does not change `between`. For
    `middle_percentiles`, the bounds are the `low` and `high` percentiles (numpy's linear method).
    For `robust_sd`, the bounds are the median minus and plus `sds` robust SDs, the robust SD being
    the median absolute deviation times `fouri.stats.MAD_TO_SD`. For `between`, the bounds are `low`
    and `high`.

    A cell is kept when the value lies within the bounds, both bounds included. A NaN value is never
    kept. An infinite value is kept only when the bound of the same sign is infinite. When no cell
    has a finite value, no cell is kept. With `per_sample` true, this applies to each sample
    separately.

    Parameters
    ----------
    table : pd.DataFrame
        The cell table. Must have the rule's feature column, and a `sample_ID` column for a
        `per_sample` rule.
    rule : Mapping[str, Any]
        A filter rule, in the layout given in the module's `Notes`.

    Returns
    -------
    pd.Series
        True for each cell kept, with the index of `table`.
    """
    kind = _check_rule(table, rule)
    feature = table[rule["feature"]]
    per_sample = rule.get("per_sample", False)
    if not per_sample or kind is FilterRule.BETWEEN:
        return _keep_group(feature, rule, kind)
    return cast(
        pd.Series, feature.groupby(table["sample_ID"], observed=True).transform(_keep_group, rule=rule, kind=kind)
    )


def _keep_group(values: pd.Series, rule: Mapping[str, Any], kind: FilterRule) -> pd.Series:
    values_finite = values[np.isfinite(values)]
    if values_finite.empty:
        return pd.Series(data=False, index=values.index, dtype=bool)

    match kind:
        case FilterRule.MIDDLE_PERCENTILES:
            low = np.percentile(values_finite, cast(float, rule["low"]))
            high = np.percentile(values_finite, cast(float, rule["high"]))

        case FilterRule.BETWEEN:
            low = cast(float, rule["low"])
            high = cast(float, rule["high"])

        case FilterRule.ROBUST_SD:
            sds = cast(float, rule["sds"])
            median, robust_sd = robust_location_scale(values_finite.to_numpy())
            bound = sds * robust_sd

            low = median - bound
            high = median + bound

    return cast(pd.Series, (values >= low) & (values <= high))


def _check_rule(table: pd.DataFrame, rule: Mapping[str, Any]) -> FilterRule:
    name = rule.get("name")
    if name is None:
        raise ValueError("A saved filter can't be applied: it has no name.")
    for key in ("rule", "feature"):
        if key not in rule:
            raise ValueError(f"The filter '{name}' can't be applied. It does not have a {key} key.")
    try:
        kind = FilterRule(rule["rule"])
    except ValueError as e:
        raise ValueError(
            f"Invalid rule name: {rule['rule']}. Must be one of: {(', ').join(r for r in FilterRule)}"
        ) from e

    for key in kind.fields:
        if key not in rule:
            raise ValueError(f"Invalid rule {kind}: it does not have a '{key}' key, which is required.")

    feature = rule["feature"]
    if feature not in table.columns:
        raise ValueError(f"The filter '{name}' needs the {feature} column, which the cell table does not have.")
    per_sample = rule.get("per_sample", False)
    if per_sample and "sample_ID" not in table.columns:
        raise ValueError(f"Filter '{name}' is set per sample, but the cell table has no sample_ID column.")
    if per_sample and pd.isna(table["sample_ID"]).any():
        raise ValueError(
            "Some wells have no sample ID, so a per-sample filter can't be applied. "
            "Set their IDs on the Experiment page."
        )

    low = rule.get("low", -1)
    high = rule.get("high", -1)
    sds = rule.get("sds", -1)
    match kind:
        case FilterRule.MIDDLE_PERCENTILES if not ((0 <= low <= 100) and (0 <= high <= 100) and (low < high)):
            raise ValueError(
                f"Invalid low/high values for '{kind}' rule. Low and high must be in [0, 100] and "
                f"low must be less than high. Got low={low}, high={high}."
            )
        case FilterRule.BETWEEN if low > high:
            raise ValueError(
                f"Invalid low/high values for '{kind}' rule. "
                f"Low must be less than or equal to high. Got low={low}, high={high}."
            )
        case FilterRule.ROBUST_SD if sds <= 0:
            raise ValueError(f"Invalid sds value for '{kind}' rule. sds must be greater than 0. Got sds={sds}")

    return kind


def apply_filters(table: pd.DataFrame, rules: Sequence[Mapping[str, Any]]) -> tuple[pd.Series, dict[str, int]]:
    """Apply filter rules to a cell table and count the cells left out by each rule.

    Checks every rule as `keep` does before applying any rule. A rule that cannot be applied raises
    `ValueError` (`keep`). Each rule is applied to every cell of `table` with `keep`, regardless of
    the other rules. With no rule, every cell is included.

    Parameters
    ----------
    table : pd.DataFrame
        The cell table.
    rules : Sequence[Mapping[str, Any]]
        The filter rules, in the layout given in the module's `Notes`.

    Returns
    -------
    included : pd.Series
        True for each cell kept by every rule, named `included`, with the index of `table`.
    counts : dict[str, int]
        The number of cells left out by each rule alone, keyed by the rule's name, in the order of
        `rules`.

    Notes
    -----
    Of two rules with one name, `counts` holds the count of the later rule.
    """
    for rule in rules:
        _check_rule(table, rule)

    included = pd.Series(data=True, index=table.index, dtype=bool)

    counts: dict[str, int] = {}
    for rule in rules:
        kept = keep(table, rule)
        included &= kept
        count = int((~kept).sum())  # count of cells dropped by this rule
        counts[rule["name"]] = count

    included.name = "included"

    return included, counts
