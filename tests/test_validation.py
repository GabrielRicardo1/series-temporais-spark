import numpy as np
import pandas as pd
import pytest

from tslib import baselines, metrics
from tslib.validation import backtest, expanding_splits, score


def test_splits_never_look_ahead():
    splits = list(expanding_splits(20, initial=10, horizon=3, step=2))
    assert len(splits) == 4
    for train, test in splits:
        assert train.max() < test.min()
        assert train.min() == 0 and len(test) == 3


def test_backtest_on_a_line_favours_drift():
    s = pd.Series(np.arange(30, dtype=float), index=pd.date_range("2024-01-01", periods=30))
    res = backtest(s, {"naive": baselines.naive, "drift": baselines.drift}, initial=10, horizon=5)
    errors = score(res, metrics.mae)
    assert errors["drift"] == pytest.approx(0)
    assert errors["naive"] == pytest.approx(3)
    assert (res["date"] > res["origin"]).all()


def test_backtest_checks_forecast_length():
    s = pd.Series(np.ones(12))
    with pytest.raises(ValueError):
        backtest(s, {"bad": lambda h, n: np.ones(n + 1)}, initial=6, horizon=2)
