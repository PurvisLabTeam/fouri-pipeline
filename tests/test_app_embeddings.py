import pandas as pd
import pytest
from builders import with_metadata

from fouri.app.embeddings import read_number, sample_names
from fouri.config import Experiment


@pytest.mark.parametrize("ranking_k", [1, 2, 3])
def test_the_set_up_refuses_a_ranking_k_below_4(ranking_k: int) -> None:
    number, problem = read_number(float(ranking_k), "ranking_k")

    assert number is None
    assert problem is not None
    assert read_number(4.0, "ranking_k") == (4, None)


def test_each_sample_is_named_by_the_condition_of_its_first_well_in_plate_order(experiment: Experiment) -> None:
    exp = with_metadata(experiment, "C02", sample_ID=2)
    exp = with_metadata(exp, "B02", treatment_time=None)
    cells = pd.DataFrame({"well": ["C02", "C02", "B03", "B02"], "sample_ID": [2, 2, 2, 1]})

    assert sample_names(cells, exp) == {1: "1: control", 2: "2: drug B · 24h"}
