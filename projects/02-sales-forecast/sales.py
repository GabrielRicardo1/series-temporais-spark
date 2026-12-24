"""Monthly sales: data, the Spark ML pipelines, their numpy twins and a backtest that runs on Spark.

Only pandas, numpy and pyspark are imported at module level, so the jobs in
jobs/ run on a cluster that has this folder but not the repo's tslib.
"""
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

# The course deploy script forecasts these six months.
DEPLOY_MONTHS = ["2025-01", "2025-02", "2025-03", "2025-04", "2025-05", "2025-06"]

# t counts months from this year, so a month gets the same t in any history.
EPOCH_YEAR = 2000

# IBGE monthly retail survey (PMC), table 8880, index 2022=100, Brazil.
SIDRA_PMC_URL = ("https://apisidra.ibge.gov.br/values/t/8880/n1/all/v/7169/p/all/"
                 "c11046/{code}/f/c")
PMC_CODES = {"volume": 56734, "nominal": 56733}


def load_course(path=DATA / "sales.csv"):
    df = pd.read_csv(path)
    idx = pd.DatetimeIndex(pd.to_datetime(df["Date"], format="%Y-%m"), freq="MS")
    return pd.Series(df["Sales"].to_numpy(dtype=float), index=idx, name="sales")


def parse_sidra(payload):
    rows = payload[1:]  # the first row holds the column labels
    idx = pd.to_datetime([r["D3C"] for r in rows], format="%Y%m")
    s = pd.Series([float(r["V"]) for r in rows], index=idx, name="pmc").sort_index()
    return s.asfreq("MS")


def load_retail(path=DATA / "pmc_retail_volume.csv"):
    df = pd.read_csv(path)
    idx = pd.DatetimeIndex(pd.to_datetime(df["month"], format="%Y-%m"), freq="MS")
    return pd.Series(df["index"].to_numpy(dtype=float), index=idx, name="pmc")


def download_retail(kind="volume", path=DATA / "pmc_retail_volume.csv"):
    """Fetch the PMC series from SIDRA and overwrite the snapshot kept in data/.

    The IBGE revises recent months, so the notebook reads the snapshot and this
    is only called on purpose.
    """
    from tslib.sources import cached_get

    url = SIDRA_PMC_URL.format(code=PMC_CODES[kind])
    s = parse_sidra(json.loads(cached_get(url, f"sidra_pmc_{kind}.json", refresh=True)))
    out = pd.DataFrame({"month": s.index.strftime("%Y-%m"), "index": s.to_numpy()})
    out.to_csv(path, index=False)
    return s


# Calendar. Same columns in pandas (for the numpy models) and in Spark (for the pipelines).

def calendar_frame(dates):
    dates = pd.DatetimeIndex(dates)
    return pd.DataFrame({"date": dates, "year": dates.year, "month": dates.month,
                         "month0": dates.month - 1,
                         "t": (dates.year - EPOCH_YEAR) * 12 + dates.month - 1})


def add_calendar(sdf, date_col="date"):
    from pyspark.sql import functions as F

    d = F.col(date_col)
    return (sdf.withColumn("year", F.year(d)).withColumn("month", F.month(d))
               .withColumn("month0", F.month(d) - 1)
               .withColumn("t", (F.year(d) - EPOCH_YEAR) * 12 + F.month(d) - 1))


def to_spark(spark, series):
    pdf = pd.DataFrame({"date": series.index.strftime("%Y-%m-%d"),
                        "sales": series.to_numpy(dtype=float)})
    from pyspark.sql import functions as F

    # a few hundred rows: one partition instead of one per core
    sdf = spark.createDataFrame(pdf).coalesce(1)
    return add_calendar(sdf.withColumn("date", F.to_date("date")))


def months_frame(spark, months):
    """Spark rows for future months given as 'YYYY-MM' strings."""
    from pyspark.sql import functions as F

    sdf = spark.createDataFrame([(m + "-01",) for m in months], ["date"]).coalesce(1)
    return add_calendar(sdf.withColumn("date", F.to_date("date")))


def next_months(last, n):
    start = pd.Timestamp(last) + pd.DateOffset(months=1)
    return list(pd.date_range(start, periods=n, freq="MS").strftime("%Y-%m"))


def spark_session(app, master=None):
    """Session for the jobs. spark-submit sets the master itself; plain `python jobs/x.py` runs local."""
    import os
    import sys

    from pyspark.sql import SparkSession

    builder = (SparkSession.builder.appName(app)
               .config("spark.sql.session.timeZone", "UTC")
               .config("spark.ui.showConsoleProgress", "false"))
    if master or "PYSPARK_GATEWAY_PORT" not in os.environ:
        builder = builder.master(master or "local[*]")
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


# Spark ML pipelines

def course_pipeline():
    """The course model: year and month number as two numeric features, sales as label."""
    from pyspark.ml import Pipeline
    from pyspark.ml.feature import SQLTransformer, VectorAssembler
    from pyspark.ml.regression import LinearRegression

    return Pipeline(stages=[
        VectorAssembler(inputCols=["year", "month"], outputCol="features"),
        LinearRegression(featuresCol="features", labelCol="sales"),
        SQLTransformer(statement="SELECT *, prediction AS forecast FROM __THIS__"),
    ])


def seasonal_pipeline():
    """Log sales on a linear trend and one dummy per month (December is the base)."""
    from pyspark.ml import Pipeline
    from pyspark.ml.feature import OneHotEncoder, SQLTransformer, VectorAssembler
    from pyspark.ml.regression import LinearRegression

    return Pipeline(stages=[
        OneHotEncoder(inputCol="month0", outputCol="month_vec", dropLast=True),
        VectorAssembler(inputCols=["t", "month_vec"], outputCol="features"),
        LinearRegression(featuresCol="features", labelCol="log_sales", solver="normal"),
        SQLTransformer(statement="SELECT *, exp(prediction) AS forecast FROM __THIS__"),
    ])


def last_window(sdf, window):
    """Keep the last `window` months of a frame that has the calendar columns."""
    if window is None:
        return sdf
    from pyspark.sql import functions as F

    t_max = sdf.agg(F.max("t")).first()[0]
    return sdf.filter(F.col("t") > t_max - window)


def fit_seasonal(sdf, window=84):
    """Fit the seasonal pipeline on the last `window` months (all months if None)."""
    from pyspark.sql import functions as F

    train = last_window(sdf, window).withColumn("log_sales", F.log("sales"))
    return seasonal_pipeline().fit(train)


def seasonal_effects(model):
    """Coefficients of a fitted seasonal pipeline as monthly growth and month-vs-December ratios."""
    lr = model.stages[2]
    coef = np.asarray(lr.coefficients.toArray())
    months = pd.Index(range(1, 12), name="month")
    return {"monthly_growth": float(np.exp(coef[0]) - 1),
            "month_vs_december": pd.Series(np.exp(coef[1:]), index=months)}


# numpy twins of the pipelines, fast enough to refit at every backtest origin

def course_design(cal):
    return np.column_stack([np.ones(len(cal)), cal["year"], cal["month"]]).astype(float)


def seasonal_design(cal):
    month0 = cal["month0"].to_numpy()
    dummies = np.zeros((len(cal), 11))
    rows = np.flatnonzero(month0 < 11)
    dummies[rows, month0[rows]] = 1.0
    return np.column_stack([np.ones(len(cal)), cal["t"].to_numpy(float), dummies])


def ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def course_regression(start):
    """Forecaster(history, horizon) for a series that starts at `start`."""
    def forecaster(history, horizon):
        history = np.asarray(history, dtype=float)
        cal = calendar_frame(pd.date_range(start, periods=len(history) + horizon, freq="MS"))
        X = course_design(cal)
        n = len(history)
        return X[n:] @ ols(X[:n], history)
    return forecaster


def seasonal_regression(start, window=84):
    def forecaster(history, horizon):
        history = np.asarray(history, dtype=float)
        n = len(history)
        cal = calendar_frame(pd.date_range(start, periods=n + horizon, freq="MS"))
        X = seasonal_design(cal)
        first = 0 if window is None else max(0, n - window)
        beta = ols(X[first:n], np.log(history[first:]))
        return np.exp(X[n:] @ beta)
    return forecaster


# Backtest on Spark: one group per (origin, model), each fitted by a Python worker

@contextmanager
def shipped_by_value():
    """Make cloudpickle send this module and tslib to the Python workers by value.

    The workers do not see the project folder on their path, so functions from
    these modules would fail to unpickle there if sent by reference. The setting
    is global to cloudpickle, so it is undone on exit.
    """
    import sys

    from pyspark import cloudpickle

    added = []
    already = set(cloudpickle.list_registry_pickle_by_value())
    for name, module in list(sys.modules.items()):
        if name == __name__ or name == "tslib" or name.startswith("tslib."):
            if name not in already:
                cloudpickle.register_pickle_by_value(module)
                added.append(module)
    try:
        yield
    finally:
        for module in added:
            cloudpickle.unregister_pickle_by_value(module)


def spark_backtest(spark, series, forecasters, initial, horizon, step=1, partitions=None):
    """Same result as tslib.validation.backtest, with the refits spread over Spark tasks.

    The forecasters travel to the workers with cloudpickle, so they must not hold a
    SparkSession or anything else that cannot be pickled. `partitions` defaults to
    the cluster's default parallelism.
    """
    series = pd.Series(series)
    values = series.to_numpy(dtype=float)
    n = len(values)
    origins = list(range(initial, n - horizon + 1, step))
    if not origins:
        raise ValueError("no origin fits: initial plus horizon is past the end of the series")
    tasks = [(o, name) for o in origins for name in forecasters]
    sdf = spark.createDataFrame(tasks, "n_train int, model string").coalesce(1)
    sdf = sdf.repartition(partitions or spark.sparkContext.defaultParallelism)

    def run(pdf):
        n_train = int(pdf["n_train"].iloc[0])
        name = pdf["model"].iloc[0]
        pred = np.asarray(forecasters[name](values[:n_train], horizon), dtype=float)
        if pred.shape != (horizon,):
            raise ValueError(f"{name} returned shape {pred.shape}, expected ({horizon},)")
        return pd.DataFrame({"n_train": n_train, "model": name,
                             "h": np.arange(1, horizon + 1), "forecast": pred})

    with shipped_by_value():
        out = (sdf.groupBy("n_train", "model")
                  .applyInPandas(run, "n_train int, model string, h int, forecast double")
                  .toPandas())
    pos = out["n_train"].to_numpy() + out["h"].to_numpy() - 1
    res = pd.DataFrame({"origin": series.index[out["n_train"].to_numpy() - 1],
                        "date": series.index[pos], "h": out["h"].to_numpy(),
                        "model": out["model"].to_numpy(), "actual": values[pos],
                        "forecast": out["forecast"].to_numpy()})
    order = {name: i for i, name in enumerate(forecasters)}
    res["_m"] = res["model"].map(order)
    return (res.sort_values(["origin", "_m", "h"]).drop(columns="_m")
               .reset_index(drop=True))


def score_table(results, scale):
    """MAE, RMSE, sMAPE and MASE per model; `scale` is the in-sample MAE of the seasonal naive."""
    from tslib.metrics import mae, rmse, smape
    from tslib.validation import score

    table = pd.DataFrame({"mae": score(results, mae), "rmse": score(results, rmse),
                          "smape": score(results, smape)})
    table["mase"] = table["mae"] / scale
    return table.sort_values("mae")


def seasonal_naive_scale(values, m=12):
    values = np.asarray(values, dtype=float)
    return float(np.mean(np.abs(values[m:] - values[:-m])))


def interval_from_backtest(results, model, levels=(0.1, 0.9)):
    """Empirical interval: quantiles of log(actual / forecast) for each step ahead."""
    r = results[results["model"] == model]
    ratio = np.log(r["actual"] / r["forecast"])
    q = ratio.groupby(r["h"]).quantile(list(levels)).unstack()
    q.columns = ["lo", "hi"]
    return q


def cached_csv(path, compute, refresh=False, **read_kwargs):
    """Read a saved result, or compute it and save it (slow backtests)."""
    path = Path(path)
    if path.exists() and not refresh:
        return pd.read_csv(path, **read_kwargs)
    df = compute()
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return pd.read_csv(path, **read_kwargs)


INK = "#191919"
MUTED = "#666666"
CONTEXT = "#b4b4b4"
HIGHLIGHT = "#257de0"
SECOND = "#f47230"


PT_MONTHS = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]


def month_year_formatter():
    """Tick labels like jan/25."""
    from matplotlib.dates import num2date
    from matplotlib.ticker import FuncFormatter

    def fmt(x, _):
        d = num2date(x)
        return f"{PT_MONTHS[d.month - 1]}/{d:%y}"
    return FuncFormatter(fmt)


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
