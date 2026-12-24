import numpy as np


def _arrays(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(f"shapes differ: {y_true.shape} and {y_pred.shape}")
    return y_true, y_pred


def mae(y_true, y_pred):
    y_true, y_pred = _arrays(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true, y_pred):
    y_true, y_pred = _arrays(y_true, y_pred)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def smape(y_true, y_pred):
    """Symmetric MAPE in percent; pairs where both values are zero count as 0."""
    y_true, y_pred = _arrays(y_true, y_pred)
    denom = np.abs(y_true) + np.abs(y_pred)
    ratio = np.divide(2 * np.abs(y_true - y_pred), denom,
                      out=np.zeros_like(denom), where=denom != 0)
    return float(100 * np.mean(ratio))


def mase(y_true, y_pred, y_train, m=1):
    """MAE scaled by the in-sample MAE of the seasonal naive forecast with period m."""
    y_train = np.asarray(y_train, dtype=float)
    if len(y_train) <= m:
        raise ValueError("training series must be longer than the season")
    scale = np.mean(np.abs(y_train[m:] - y_train[:-m]))
    if scale == 0:
        raise ValueError("seasonal naive has zero in-sample error, MASE undefined")
    return mae(y_true, y_pred) / scale
