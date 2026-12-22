import numpy as np
import pytest

from boston_pipeline.relief import sample


def test_survey_grid():
    class Survey:
        def at(self, x, y):
            return x + 2 * y

    grid = sample(Survey())
    assert grid['west'] == -760
    assert grid['north'] == -480
    assert grid['step'] == 20
    assert grid['heights'][0][0] == -760 + 2 * 480
    assert grid['heights'][-1][-1] == 420 - 2 * 900


def test_missing_survey():
    class Missing:
        def at(self, x, y):
            return np.full(x.shape, np.nan)

    with pytest.raises(ValueError, match="does not cover"):
        sample(Missing())
