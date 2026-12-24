"""Active users on a website: loading, stationarity checks and the forecasters compared in the notebooks."""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import boxcox
from statsmodels.tsa.stattools import adfuller, kpss

from tslib.sources import cached_get

DATA = Path(__file__).resolve().parent / "data"
WEEK = 168

# The course split: iloc[0:16057] for training and iloc[16058:] for validation.
# Row 16057 belongs to neither.
COURSE_TRAIN_END = 16057
COURSE_VALID_START = 16058

WIKI_HOURLY_URL = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/aggregate/"
                   "{project}/all-access/user/hourly/{start}/{end}")


def load_monthly(path=DATA / "monthly_users.csv"):
    df = pd.read_csv(path, header=None, names=["month", "users"])
    idx = pd.DatetimeIndex(pd.to_datetime(df["month"], format="%Y-%m"), freq="MS")
    return pd.Series(df["users"].to_numpy(dtype=float), index=idx, name="users")


def load_hourly(path=DATA / "hourly_users.csv"):
    df = pd.read_csv(path)
    idx = pd.DatetimeIndex(pd.to_datetime(df["data"], format="%d-%m-%Y %H:%M"), freq="h")
    return pd.Series(df["usuarios_ativos"].to_numpy(dtype=float), index=idx, name="users")


def load_new_hours(path=DATA / "new_hours.csv"):
    """Timestamps to forecast. The ids are consecutive, the dates are not: 2024-02-29 is missing."""
    df = pd.read_csv(path)
    df["data"] = pd.to_datetime(df["data"], format="%d-%m-%Y %H:%M")
    return df.rename(columns={"data": "date"})


def course_split(series):
    return series.iloc[:COURSE_TRAIN_END], series.iloc[COURSE_VALID_START:]


def stationarity(series, autolag="AIC"):
    """ADF (null: unit root) and KPSS (null: stationary) on the same series."""
    x = pd.Series(series).dropna().to_numpy(dtype=float)
    adf = adfuller(x, autolag=autolag, result_object=False)
    with warnings.catch_warnings():
        # KPSS warns when the p-value falls outside its lookup table (0.01 to 0.10)
        warnings.simplefilter("ignore")
        kp = kpss(x, regression="c", nlags="auto")
    return {"adf_stat": adf[0], "adf_p": adf[1], "adf_lags": adf[2], "n": adf[3],
            "kpss_stat": kp[0], "kpss_p": kp[1]}


def stationarity_table(variants):
    rows = {name: stationarity(s) for name, s in variants.items()}
    table = pd.DataFrame(rows).T
    table["adf_says"] = np.where(table["adf_p"] < 0.05, "estacionária", "raiz unitária")
    table["kpss_says"] = np.where(table["kpss_p"] < 0.05, "não estacionária", "estacionária")
    return table


def boxcox_lambda(series):
    _, lam = boxcox(np.asarray(series, dtype=float))
    return lam


# Forecasters. Each takes the history (a numpy array that starts at the first
# observation of the series) and a horizon, so tslib.validation.backtest can run them.

def ses(history, horizon, alpha=0.2):
    """Course version 1: simple exponential smoothing with alpha fixed at 0.2."""
    from statsmodels.tsa.holtwinters import SimpleExpSmoothing

    fit = SimpleExpSmoothing(np.asarray(history, float),
                             initialization_method="estimated").fit(smoothing_level=alpha)
    return fit.forecast(horizon)


def holt(history, horizon, alpha=0.9):
    """Course version 2: additive trend, alpha fixed at 0.9, the rest estimated."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    fit = ExponentialSmoothing(np.asarray(history, float), trend="add").fit(smoothing_level=alpha)
    return fit.forecast(horizon)


def arima_log(history, horizon, order=(2, 1, 0)):
    """Course version 3: ARIMA on log users, forecast brought back with exp."""
    from statsmodels.tsa.arima.model import ARIMA

    fit = ARIMA(np.log(np.asarray(history, float)), order=order).fit()
    return np.exp(fit.forecast(horizon))


def sarimax_log(history, horizon, order=(6, 1, 0), seasonal_order=(0, 1, 1, 12)):
    """Course version 4: SARIMAX on log users with the course's 12-hour season."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    fit = SARIMAX(np.log(np.asarray(history, float)), trend="n", order=order,
                  seasonal_order=seasonal_order).fit(disp=False)
    return np.exp(fit.forecast(horizon))


def hour_of_week_design(start, n, period=WEEK):
    """Linear trend plus one dummy per position in the period (no separate intercept)."""
    t = np.arange(n, dtype=float)
    pos = (start + np.arange(n)) % period
    dummies = np.zeros((n, period))
    dummies[np.arange(n), pos] = 1.0
    return np.column_stack([t, dummies])


def fit_hour_of_week(history, weeks=12, period=WEEK):
    """Least squares of log users on a trend and hour-of-week effects, last `weeks` weeks only.

    Positions are counted from the first observation of the history, so the
    forecaster needs no calendar as long as the series has no gaps.
    """
    history = np.asarray(history, dtype=float)
    window = min(len(history), weeks * period)
    if window < period + 2:
        raise ValueError("need at least one full period plus two points")
    start = len(history) - window
    X = hour_of_week_design(start, window, period)
    beta, *_ = np.linalg.lstsq(X, np.log(history[start:]), rcond=None)
    resid = np.log(history[start:]) - X @ beta
    return {"beta": beta, "start": start, "window": window, "period": period,
            "n": len(history), "resid_sd": float(resid.std(ddof=X.shape[1]))}


def predict_hour_of_week(model, horizon):
    X = hour_of_week_design(model["n"], horizon, model["period"])
    X[:, 0] = np.arange(model["window"], model["window"] + horizon)
    return np.exp(X @ model["beta"])


def hour_of_week(history, horizon, weeks=12):
    return predict_hour_of_week(fit_hour_of_week(history, weeks), horizon)


def make_hour_of_week(weeks):
    def forecaster(history, horizon):
        return hour_of_week(history, horizon, weeks)
    forecaster.__name__ = f"hour_of_week_{weeks}w"
    return forecaster


def interval_from_backtest(results, model, levels=(0.1, 0.9), bucket=24):
    """Empirical interval: quantiles of log(actual / forecast) by step ahead.

    Steps are pooled in blocks of `bucket` hours (one day by default), since a
    backtest with a few origins has too few errors per single step.
    """
    r = results[results["model"] == model]
    block = (r["h"] - 1) // bucket
    ratio = np.log(r["actual"] / r["forecast"])
    q = ratio.groupby(block).quantile(list(levels)).unstack()
    q.columns = ["lo", "hi"]
    steps = np.arange(1, r["h"].max() + 1)
    out = q.loc[(steps - 1) // bucket].set_index(pd.Index(steps, name="h"))
    return out


def forecast_new_hours(history, new, weeks=12, ratios=None):
    """Forecast the rows of load_new_hours() from the full hourly series.

    Steps ahead come from the ids, not the dates, because the moved calendar
    skips 2024-02-29 while the underlying hours are consecutive. `ratios` is the
    table from interval_from_backtest; steps beyond its last horizon reuse the
    widest row, which understates the uncertainty far out.
    """
    history = np.asarray(history, dtype=float)
    steps = new["id"].to_numpy() - len(history) + 1
    if steps[0] != 1 or (np.diff(steps) != 1).any():
        raise ValueError("ids must continue right after the history, one per hour")
    model = fit_hour_of_week(history, weeks)
    point = predict_hour_of_week(model, len(steps))
    out = pd.DataFrame({"id": new["id"].to_numpy(), "date": new["date"].to_numpy(),
                        "forecast": point})
    if ratios is not None:
        h = np.minimum(steps, ratios.index.max())
        out["lo"] = point * np.exp(ratios.loc[h, "lo"].to_numpy())
        out["hi"] = point * np.exp(ratios.loc[h, "hi"].to_numpy())
    return out


def original_calendar(index, years=9):
    """The hourly course data is the JetRail practice set with every date moved 9 years ahead."""
    return pd.DatetimeIndex(index) - pd.DateOffset(years=years)


def parse_hourly_pageviews(payload, tz="America/Sao_Paulo"):
    items = payload["items"]
    idx = pd.to_datetime([i["timestamp"] for i in items], format="%Y%m%d%H", utc=True)
    s = pd.Series([float(i["views"]) for i in items], index=idx, name="views")
    full = pd.date_range(s.index.min(), s.index.max(), freq="h", tz="UTC")
    return s.reindex(full).tz_convert(tz)


def wikipedia_hourly(project="pt.wikipedia", start="2023010100", end="2026113023"):
    """Hourly human pageviews from the Wikimedia API (UTC hours, cached in data/raw).

    Missing hours come back as NaN after the reindex; the notebook fills them.
    """
    url = WIKI_HOURLY_URL.format(project=project, start=start, end=end)
    text = cached_get(url, f"pageviews_hourly_{project}_{start}_{end}.json")
    return parse_hourly_pageviews(json.loads(text))


def holt_winters_monthly(history, horizon):
    """Additive trend and multiplicative 12-month season, damped, on the raw series."""
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    fit = ExponentialSmoothing(np.asarray(history, float), trend="add", damped_trend=True,
                               seasonal="mul", seasonal_periods=12).fit()
    return fit.forecast(horizon)


def airline(history, horizon):
    """SARIMA(0,1,1)(0,1,1,12) on log values, the classic model for this series."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    fit = SARIMAX(np.log(np.asarray(history, float)), order=(0, 1, 1),
                  seasonal_order=(0, 1, 1, 12)).fit(disp=False)
    return np.exp(fit.forecast(horizon))


def cached_csv(path, compute, refresh=False, **read_kwargs):
    """Read a saved result, or compute it and save it (slow backtests)."""
    path = Path(path)
    if path.exists() and not refresh:
        return pd.read_csv(path, **read_kwargs)
    df = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.round(3).to_csv(path, index=False)
    return pd.read_csv(path, **read_kwargs)


INK = "#191919"
MUTED = "#666666"
CONTEXT = "#b4b4b4"
HIGHLIGHT = "#257de0"
SECOND = "#f47230"


def plot_style():
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelcolor": MUTED,
        "axes.edgecolor": CONTEXT, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK,
        "lines.linewidth": 1.4, "legend.frameon": False,
    })
