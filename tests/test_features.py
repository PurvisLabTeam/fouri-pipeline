import pandas as pd
import pytest
from builders import aligned, converted, measured, segmented, varied_cell_data, with_metadata

from fouri import features, io
from fouri.config import Experiment

METADATA = {
    "B02": ("control", "24h", 1),
    "B03": ("drug B", "24h", 2),
    "C02": ("drug B", "96h", 3),
}


def test_metadata_joins_its_own_well(experiment: Experiment) -> None:
    varied_cell_data(experiment)

    table = features.build_fullest_df(experiment, experiment.well_list)

    columns = ["well", "treatment", "treatment time", "sample_ID"]
    for well, treatment, treatment_time, sample in table[columns].itertuples(index=False):
        assert (treatment, treatment_time, sample) == METADATA[well]


def test_treatment_time_is_renamed(experiment: Experiment) -> None:
    varied_cell_data(experiment)

    table = features.build_fullest_df(experiment, experiment.well_list)

    assert table.set_index("well")["treatment time"].groupby(level=0).first().to_dict() == {
        well: values[1] for well, values in METADATA.items()
    }


def test_sample_id_is_a_category_of_numbers(experiment: Experiment) -> None:
    varied_cell_data(experiment)

    table = features.build_fullest_df(experiment, experiment.well_list)

    assert isinstance(table["sample_ID"].dtype, pd.CategoricalDtype)
    assert list(table["sample_ID"].cat.categories) == [1, 2, 3]


def test_a_formula_error_other_than_a_missing_column_stops(experiment: Experiment) -> None:
    varied_cell_data(experiment)
    table = features.build_fullest_df(experiment, experiment.well_list)

    kept = features.add_derived_features(table, [{"name": "skipped", "formula": "R9_DNA_nuc_mean / nuc_area"}])
    with pytest.raises(SyntaxError):
        features.add_derived_features(table, [{"name": "broken", "formula": "nuc_area +"}])

    assert list(kept.columns) == list(table.columns)


def test_an_old_row_number_column_is_dropped(experiment: Experiment) -> None:
    varied_cell_data(experiment)
    path = io.cell_data_path(experiment, "B02")
    cells = pd.read_csv(path)
    cells.to_csv(path)

    table = features.build_fullest_df(experiment, experiment.well_list)

    assert len(table.columns) == len(cells.columns) + len(experiment.metadata_columns)


def test_measured_columns_come_from_the_round_tables(experiment: Experiment) -> None:
    unconverted = features.measured_columns(experiment)
    for well in ("B02", "B03"):
        converted(experiment, well)
    segmented(experiment, "B02")
    aligned(experiment, "B02")
    measured(experiment, "B02")
    written = set(pd.read_csv(io.cell_data_path(experiment, "B02")).columns) - {"well"}

    assert unconverted == []
    assert set(features.measured_columns(experiment)) == written


def test_reserved_names_hold_measured_metadata_and_table_columns(experiment: Experiment) -> None:
    exp = with_metadata(experiment, "C02", dose="10nM")
    unconverted = features.reserved_names(exp)
    converted(exp, "B02")

    assert unconverted == {"sample_ID", "treatment", "treatment time", "dose", "well", "label", "included"}
    assert features.reserved_names(exp) == unconverted | set(features.measured_columns(exp))
