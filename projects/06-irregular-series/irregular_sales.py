"""House sales at irregular dates: the course pipeline, a mix-adjusted monthly index and their Spark versions.

Only numpy and pandas are imported at module level (scikit-learn and pyspark inside the
Spark functions), so jobs/train.py runs on a cluster that has this folder but not tslib.
"""
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

COURSE_FEATURES = ["bedrooms", "year", "month"]
REFERENCE = {"casa": "casa_3", "apto": "apto_2"}
# From 27 July 2023 on the file repeats the year before (see copied_year).
REAL_END = pd.Timestamp("2023-07-26")
SEGMENTS = ["apto_1", "apto_2", "apto_3", "casa_2", "casa_3", "casa_4", "casa_5"]


# Data

def load_sales(path=DATA / "sales.csv"):
    """One row per sale, in file order (houses first, then apartments)."""
    df = pd.read_csv(path)
    return pd.DataFrame({
        "date": pd.to_datetime(df["data_venda"], format="%Y-%m-%d %H:%M"),
        "price": df["preco"].astype(float),
        "kind": df["tipo_imovel"],
        "bedrooms": df["numero_quartos"].astype(int),
    })


def copied_year(sales, start="2023-07-01"):
    """For each month from `start` on: how many sales have an identical sale (price, kind,
    bedrooms) on the same calendar day one year earlier."""
    from collections import Counter

    key = lambda d, x: zip(d, x["price"], x["kind"], x["bedrooms"])
    earlier = Counter(key((sales["date"] + pd.DateOffset(years=1)).dt.strftime("%Y-%m-%d"), sales))
    recent = sales[sales["date"] >= start]
    rows = []
    for date, price, kind, bedrooms in zip(recent["date"], recent["price"], recent["kind"],
                                           recent["bedrooms"]):
        k = (date.strftime("%Y-%m-%d"), price, kind, bedrooms)
        hit = earlier[k] > 0
        if hit:
            earlier[k] -= 1
        rows.append({"month": date.strftime("%Y-%m"), "day": date.day, "repeated": hit})
    return pd.DataFrame(rows)


def drop_copy(sales):
    """Sales up to REAL_END: the months after it repeat the year before."""
    return sales[sales["date"] <= REAL_END]


def segment(sales):
    """Kind x bedrooms, with the thin cells merged: houses 0-2 and apartments 0-1 and 3+."""
    b = sales["bedrooms"]
    house = "casa_" + b.clip(2, 5).astype(str)
    apt = "apto_" + b.clip(1, 3).astype(str)
    return pd.Series(np.where(sales["kind"] == "casa", house, apt), index=sales.index, name="segment")


def month_end(dates):
    return pd.DatetimeIndex(dates).to_period("M").to_timestamp(how="end").normalize()


def monthly_counts(sales):
    return sales.groupby(month_end(sales["date"])).size().rename("sales")


# The course pipeline: monthly mean of log price, bedrooms rounded, year and month as numbers

def course_monthly(sales):
    """Same table as the course after resample('ME').mean(), with house share kept aside.

    The course drops the house share and rounds the mean bedrooms to an integer.
    numpy rounds half to even and Spark rounds half up; no month lands on x.5 with
    an odd x, so both give the same column here.
    """
    d = pd.DataFrame({"log_price": np.log(sales["price"].to_numpy()),
                      "bedrooms_mean": sales["bedrooms"].to_numpy(dtype=float),
                      "house_share": (sales["kind"] == "casa").to_numpy(dtype=float)},
                     index=month_end(sales["date"]))
    m = d.groupby(level=0).mean()
    m["sales"] = d.groupby(level=0).size()
    m["bedrooms"] = np.round(m["bedrooms_mean"])
    m["year"] = m.index.year
    m["month"] = m.index.month
    m.index.name = "date"
    return m


def course_split(monthly, frac=0.8):
    cut = int(len(monthly) * frac)
    return monthly.iloc[:cut], monthly.iloc[cut:]


def fit_course(train, features=COURSE_FEATURES, target="log_price"):
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_pipeline(StandardScaler(), LinearRegression())
    model.fit(train[features], train[target])
    return model


def course_forecast(model, bedrooms, year, month):
    x = pd.DataFrame({"bedrooms": [float(bedrooms)], "year": [year], "month": [month]})
    return float(np.exp(model.predict(x)[0]))


# Mix-adjusted indices: log price on one dummy per month and kind, plus bedrooms within kind.
# Houses and apartments get separate month effects because they did not move together.

def design(sales, months=None):
    month = month_end(sales["date"])
    months = pd.DatetimeIndex(sorted(set(month))) if months is None else pd.DatetimeIndex(months)
    seg = segment(sales).to_numpy()
    kind = np.where(sales["kind"].to_numpy() == "casa", 0, 1)
    others = [s for s in SEGMENTS if s not in REFERENCE.values()]
    m_pos = months.get_indexer(month)
    if (m_pos < 0).any():
        raise ValueError("sales outside the given months")
    n_m = len(months)
    X = np.zeros((len(sales), 2 * n_m + len(others)))
    X[np.arange(len(sales)), kind * n_m + m_pos] = 1.0
    for j, s in enumerate(others):
        X[:, 2 * n_m + j] = seg == s
    return X, months, others


def hedonic_index(sales):
    """Least squares, no intercept. Column casa is the log price of a 3-bedroom house each
    month, column apto the log price of a 2-bedroom apartment; months without sales of a
    kind are NaN. The effects are log differences to the reference segment of the same kind."""
    X, months, others = design(sales)
    y = np.log(sales["price"].to_numpy())
    n_m = len(months)
    # Normal equations on the columns that have sales, the same solver Spark uses.
    # lstsq on the full dense matrix gives the same answer two orders of magnitude slower.
    seen = X.sum(axis=0) > 0
    Xs = X[:, seen]
    beta = np.zeros(X.shape[1])
    beta[seen] = np.linalg.solve(Xs.T @ Xs, Xs.T @ y)
    coef = np.where(seen[:2 * n_m], beta[:2 * n_m], np.nan)
    index = pd.DataFrame({"casa": coef[:n_m], "apto": coef[n_m:]}, index=months)
    index.index.name = "date"
    effects = pd.Series(beta[2 * n_m:], index=others, name="effect")
    resid = pd.Series(y - X @ beta, index=sales.index, name="resid")
    return index, effects, resid


def segment_effects_table(effects):
    out = pd.concat([pd.Series({s: 0.0 for s in REFERENCE.values()}), effects]).reindex(SEGMENTS)
    return out.rename("effect")


def segment_kind(segments):
    return pd.Series(segments).str.split("_").str[0].to_numpy()


def fixed_basket(index, effects, weights):
    """Log of the mean price of a fixed basket of segments (weights sum to one).
    Apartment months without sales take the previous month's value."""
    eff = segment_effects_table(effects)
    filled = index.ffill().bfill()
    price = sum(w * np.exp(filled[segment_kind([s])[0]] + eff[s]) for s, w in weights.items())
    return np.log(price).rename("basket")


# Forecasting the monthly series

def _baselines():
    from tslib import baselines as bl

    return {
        "ingênua": bl.naive,
        "média 12 meses": lambda h, n: bl.mean(h[-12:], n),
        "ingênua sazonal": lambda h, n: bl.seasonal_naive(h, n, 12),
        "drift": bl.drift,
    }


def backtest_monthly(frame, target, initial=48, horizon=12, step=6, course=True,
                     features=COURSE_FEATURES):
    """Expanding-window backtest on a monthly frame (index = month end).

    The course regression is refit at every origin and gets the observed rounded
    bedrooms of the months it forecasts, as in the course's own test. On the adjusted
    series it runs with year and month only (features=["year", "month"]).
    """
    rows = []
    n = len(frame)
    origin = initial
    models = _baselines()
    while origin + horizon <= n:
        hist, fut = frame.iloc[:origin], frame.iloc[origin:origin + horizon]
        preds = {name: f(hist[target].to_numpy(), horizon) for name, f in models.items()}
        if course:
            preds["regressão do curso"] = fit_course(hist, features, target).predict(fut[features])
        for name, p in preds.items():
            for h, (date, actual, f) in enumerate(zip(fut.index, fut[target], p), start=1):
                rows.append({"origin": hist.index[-1], "date": date, "h": h, "model": name,
                             "actual": actual, "forecast": float(f)})
        origin += step
    return pd.DataFrame(rows)


def index_level(index, window=12):
    """Mean of the last `window` observed months of each kind's index."""
    return pd.Series({k: index[k].dropna().iloc[-window:].mean() for k in index.columns})


def segment_prices(level, effects):
    """Price of each segment implied by an index level per kind."""
    eff = segment_effects_table(effects)
    kinds = segment_kind(eff.index)
    return pd.Series(np.exp(level.reindex(kinds).to_numpy() + eff.to_numpy()), index=eff.index)


# Predicting single sales after a cutoff

def predict_sales(sales, cutoff, window=12):
    """Price predictions for every sale after `cutoff` (a month end), from data up to it.

    curso, por imóvel   course regression fed with each sale's own bedrooms
    curso, por mês      the course's monthly prediction, same for every sale in the month
    mediana do segmento median price of the kind x bedrooms cell in the last 12 months
    índice + segmento   index of the sale's kind held at its last-12-month mean, plus the bedrooms effect
    """
    month = month_end(sales["date"])
    train, test = sales[month <= cutoff], sales[month > cutoff]
    monthly = course_monthly(train)
    model = fit_course(monthly)
    t_month = month_end(test["date"])

    per_sale = pd.DataFrame({"bedrooms": test["bedrooms"].astype(float).to_numpy(),
                             "year": t_month.year, "month": t_month.month})
    test_monthly = course_monthly(test)
    per_month = pd.Series(model.predict(test_monthly[COURSE_FEATURES]), index=test_monthly.index)

    seg_train, seg_test = segment(train), segment(test)
    recent = month_end(train["date"]) > cutoff - pd.DateOffset(months=window)
    seg_median = np.log(train["price"][recent]).groupby(seg_train[recent]).median()

    index, effects, _ = hedonic_index(train)
    seg_price = segment_prices(index_level(index, window), effects)

    out = pd.DataFrame({
        "date": test["date"].to_numpy(), "month": t_month, "segment": seg_test.to_numpy(),
        "price": test["price"].to_numpy(),
        "curso, por imóvel": np.exp(model.predict(per_sale)),
        "curso, por mês": np.exp(per_month.reindex(t_month).to_numpy()),
        "mediana do segmento": np.exp(seg_median.reindex(seg_test).to_numpy()),
        "índice + segmento": seg_price.reindex(seg_test).to_numpy(),
    }, index=test.index)
    return out


def sale_errors(pred, models=None):
    models = models or [c for c in pred.columns if c not in ("date", "month", "segment", "price")]
    rows = {}
    for m in models:
        err = pred[m] - pred["price"]
        ape = (err.abs() / pred["price"])
        rows[m] = {"MAE": err.abs().mean(), "erro mediano %": 100 * ape.median(),
                   "viés mediano %": 100 * (err / pred["price"]).median()}
    return pd.DataFrame(rows).T


# Spark versions

def to_spark(spark, path=DATA / "sales.csv"):
    """Read the course CSV with Spark, the way the course does (header, inferred schema)."""
    sdf = spark.read.csv(str(path), header=True, inferSchema=True)
    return (sdf.withColumnRenamed("data_venda", "date").withColumnRenamed("preco", "price")
               .withColumnRenamed("tipo_imovel", "kind").withColumnRenamed("numero_quartos", "bedrooms"))


def spark_course_monthly(sdf):
    from pyspark.sql import functions as F

    return (sdf.withColumn("date", F.last_day("date"))
               .groupBy("date")
               .agg(F.mean(F.log("price")).alias("log_price"),
                    F.round(F.mean("bedrooms")).cast("double").alias("bedrooms"),
                    F.mean((F.col("kind") == "casa").cast("double")).alias("house_share"),
                    F.count("*").alias("sales"))
               .withColumn("year", F.year("date"))
               .withColumn("month", F.month("date"))
               .orderBy("date"))


def spark_course_split(monthly, frac=0.8):
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    # A window with no partition moves everything to one task; the table has 162 rows.
    ranked = monthly.withColumn("row", F.row_number().over(Window.orderBy("date")))
    cut = int(ranked.count() * frac)
    return ranked.filter(F.col("row") <= cut), ranked.filter(F.col("row") > cut)


def spark_course_pipeline():
    from pyspark.ml import Pipeline
    from pyspark.ml.feature import StandardScaler, VectorAssembler
    from pyspark.ml.regression import LinearRegression

    return Pipeline(stages=[
        VectorAssembler(inputCols=COURSE_FEATURES, outputCol="raw_features"),
        StandardScaler(inputCol="raw_features", outputCol="features", withMean=True, withStd=True),
        LinearRegression(featuresCol="features", labelCol="log_price", solver="normal"),
    ])


def spark_segment_col():
    from pyspark.sql import functions as F

    b = F.col("bedrooms")
    house = F.concat(F.lit("casa_"), F.least(F.greatest(b, F.lit(2)), F.lit(5)).cast("string"))
    apt = F.concat(F.lit("apto_"), F.least(F.greatest(b, F.lit(1)), F.lit(3)).cast("string"))
    return F.when(F.col("kind") == "casa", house).otherwise(apt)


def spark_hedonic_frame(sdf):
    """Adds log price, the bedroom dummies and `cell`, a key like "casa_2011-02" for
    each (kind, month) pair."""
    from pyspark.sql import functions as F

    others = [s for s in SEGMENTS if s not in REFERENCE.values()]
    kind = F.when(F.col("kind") == "casa", "casa").otherwise("apto")
    out = (sdf.withColumn("cell", F.concat_ws("_", kind, F.date_format("date", "yyyy-MM")))
              .withColumn("segment", spark_segment_col())
              .withColumn("log_price", F.log("price")))
    for s in others:
        out = out.withColumn(f"seg_{s}", (F.col("segment") == s).cast("double"))
    return out, others


def spark_hedonic_index(sdf):
    """Same regression as hedonic_index, with Spark ML: one-hot (kind, month) cell with no
    dropped level, bedroom dummies, no intercept, normal equations.

    The StringIndexer only indexes cells that have sales, so months without apartments
    leave no empty column behind (the normal equations would be singular)."""
    from pyspark.ml import Pipeline
    from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
    from pyspark.ml.regression import LinearRegression

    frame, others = spark_hedonic_frame(sdf)
    prep = Pipeline(stages=[
        StringIndexer(inputCol="cell", outputCol="cell_idx", stringOrderType="alphabetAsc"),
        OneHotEncoder(inputCol="cell_idx", outputCol="cell_vec", dropLast=False),
        VectorAssembler(inputCols=["cell_vec"] + [f"seg_{s}" for s in others], outputCol="features"),
    ]).fit(frame)
    # The solver passes over the data more than once; without the cache each pass re-reads the CSV.
    features = prep.transform(frame).select("features", "log_price").cache()
    try:
        lr = LinearRegression(featuresCol="features", labelCol="log_price", fitIntercept=False,
                              standardization=False, regParam=0.0, solver="normal").fit(features)
    finally:
        features.unpersist()
    labels = prep.stages[0].labels
    coef = lr.coefficients.toArray()
    long = pd.DataFrame({"kind": [c.split("_")[0] for c in labels],
                         "date": month_end(pd.to_datetime([c.split("_")[1] for c in labels])),
                         "value": coef[:len(labels)]})
    index = long.pivot(index="date", columns="kind", values="value")[["casa", "apto"]]
    index.columns.name = None
    effects = pd.Series(coef[len(labels):], index=others, name="effect")
    return index, effects, lr


# Plots

INK = "#191919"
MUTED = "#666666"
CONTEXT = "#b4b4b4"
HOUSE = "#257de0"
APARTMENT = "#f47230"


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
