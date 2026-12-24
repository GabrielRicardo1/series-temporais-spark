"""Expanding-window backtest: the model only ever sees data before each forecast origin."""
import numpy as np
import pandas as pd


def expanding_splits(n, initial, horizon, step=None):
    """Yield (train_idx, test_idx) with a growing training window and a fixed horizon."""
    if initial < 1 or horizon < 1:
        raise ValueError("initial and horizon must be positive")
    step = step or horizon
    origin = initial
    while origin + horizon <= n:
        yield np.arange(origin), np.arange(origin, origin + horizon)
        origin += step


def backtest(series, forecasters, initial, horizon, step=None):
    """Run each forecaster(history, horizon) at every origin.

    Returns one row per (origin, step ahead, model) with the actual value, so any
    metric can be computed per model or per horizon afterwards.
    """
    series = pd.Series(series)
    values = series.to_numpy(dtype=float)
    rows = []
    for train_idx, test_idx in expanding_splits(len(values), initial, horizon, step):
        history = values[train_idx]
        origin = series.index[train_idx[-1]]
        for name, forecaster in forecasters.items():
            pred = np.asarray(forecaster(history, horizon), dtype=float)
            if pred.shape != (horizon,):
                raise ValueError(f"{name} returned shape {pred.shape}, expected ({horizon},)")
            for h, (i, p) in enumerate(zip(test_idx, pred), start=1):
                rows.append({"origin": origin, "date": series.index[i], "h": h,
                             "model": name, "actual": values[i], "forecast": p})
    return pd.DataFrame(rows)


def score(results, metric, by="model"):
    """Apply metric(actual, forecast) to each group of a backtest table."""
    return (results.groupby(by)
            .apply(lambda g: metric(g["actual"], g["forecast"]), include_groups=False)
            .sort_values())
