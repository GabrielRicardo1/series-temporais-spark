"""Reference forecasts every model in the repo has to beat."""
import numpy as np


def naive(history, horizon):
    history = np.asarray(history, dtype=float)
    return np.repeat(history[-1], horizon)


def seasonal_naive(history, horizon, m):
    history = np.asarray(history, dtype=float)
    if len(history) < m:
        raise ValueError("history shorter than one season")
    last_season = history[-m:]
    return np.resize(last_season, horizon)


def drift(history, horizon):
    history = np.asarray(history, dtype=float)
    if len(history) < 2:
        return naive(history, horizon)
    slope = (history[-1] - history[0]) / (len(history) - 1)
    return history[-1] + slope * np.arange(1, horizon + 1)


def mean(history, horizon):
    history = np.asarray(history, dtype=float)
    return np.repeat(history.mean(), horizon)
