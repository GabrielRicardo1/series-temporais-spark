import numpy as np
import pytest
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from tslib import baselines, metrics


def test_mae_rmse_match_sklearn():
    rng = np.random.default_rng(0)
    y, p = rng.normal(size=50), rng.normal(size=50)
    assert metrics.mae(y, p) == pytest.approx(mean_absolute_error(y, p))
    assert metrics.rmse(y, p) == pytest.approx(root_mean_squared_error(y, p))


def test_smape_handles_zeros():
    assert metrics.smape([0, 0], [0, 0]) == 0
    assert metrics.smape([1, 0], [1, 2]) == pytest.approx(100)


def test_mase_of_seasonal_naive_in_sample_is_one():
    y = np.array([1, 5, 2, 6, 3, 7, 4, 8], dtype=float)
    pred = y[:-2]
    assert metrics.mase(y[2:], pred, y, m=2) == pytest.approx(1)


def test_mase_rejects_flat_training_series():
    with pytest.raises(ValueError):
        metrics.mase([1, 2], [1, 2], [3, 3, 3], m=1)


def test_baselines():
    h = np.array([1, 2, 3, 4, 5, 6], dtype=float)
    assert baselines.naive(h, 3).tolist() == [6, 6, 6]
    assert baselines.seasonal_naive(h, 5, m=3).tolist() == [4, 5, 6, 4, 5]
    assert baselines.drift(h, 2).tolist() == [7, 8]
    assert baselines.mean(h, 1).tolist() == [3.5]
