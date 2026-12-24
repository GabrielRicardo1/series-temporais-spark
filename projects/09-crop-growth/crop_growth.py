"""Crop growth: the course pipeline on its synthetic dataset, signal tests in Spark, and the same questions on real yields."""
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
COURSE_CSV = DATA / "course_dataset.csv"

COURSE_QUESTION = "Quais condições de temperatura e umidade são ideais para o crescimento do milho?"

# Months that matter for each crop, as (offset from the harvest year, month).
# Soy and summer maize: flowering and grain fill, December to February.
# Wheat: September and October, flowering to harvest, when rain brings disease and sprouting.
WINDOWS = {
    "soja": [(-1, 12), (0, 1), (0, 2)],
    "milho": [(-1, 12), (0, 1), (0, 2)],
    "trigo": [(0, 9), (0, 10)],
}
WINDOW_LABEL = {"soja": "dez-fev", "milho": "dez-fev", "trigo": "set-out"}
BASE_YEARS = (1999, 2012)       # climatology for the anomalies, before the first backtest origin
ORIGINS = range(2013, 2025)
MIN_PAST_YEARS = 8


@contextmanager
def shipped_by_value():
    """Make cloudpickle send this project's modules and tslib to the Python workers by value.

    The workers do not have the project folder on their path, so a function from
    these modules sent by reference fails to unpickle there. Spark pickles a
    pandas UDF when applyInPandas or mapInPandas is called, so the block only
    needs to wrap that call. The registry is global to cloudpickle and is undone on exit.
    """
    import sys

    from pyspark import cloudpickle

    added = []
    already = set(cloudpickle.list_registry_pickle_by_value())
    for name, module in list(sys.modules.items()):
        path = getattr(module, "__file__", None) or ""
        ours = path and Path(path).resolve().is_relative_to(HERE)
        if (ours or name == "tslib" or name.startswith("tslib.")) and name not in already and name != "__main__":
            cloudpickle.register_pickle_by_value(module)
            added.append(module)
    try:
        yield
    finally:
        for module in added:
            cloudpickle.unregister_pickle_by_value(module)


# ---------------------------------------------------------------- course data

def course_schema():
    from pyspark.sql.types import DateType, DoubleType, StringType, StructField, StructType

    return StructType([
        StructField("data", DateType()), StructField("cultura", StringType()),
        StructField("solo", StringType()), StructField("temperatura", DoubleType()),
        StructField("umidade", DoubleType()), StructField("crescimento", DoubleType()),
    ])


def load_course(spark, path=COURSE_CSV, typed=True):
    """typed=False reads the file the way the course does: header only, every column a string."""
    reader = spark.read.option("header", True)
    if typed:
        reader = reader.schema(course_schema())
    return reader.csv(str(path))


def course_aggregates(df):
    """The two tables the course prints: growth summed per crop and averaged per soil."""
    from pyspark.sql import functions as F

    by_crop = df.groupBy("cultura").agg(F.sum("crescimento").alias("crescimento_acumulado")).orderBy("cultura")
    by_soil = df.groupBy("solo").agg(F.avg("crescimento").alias("media_crescimento")).orderBy("solo")
    return by_crop.toPandas(), by_soil.toPandas()


def course_july_stats(df):
    from pyspark.sql import functions as F

    july = df.withColumn("mes", F.month("data")).filter(F.col("mes") == 7)
    rows = (july.groupBy("cultura", "solo")
            .agg(F.avg("temperatura").alias("media_temperatura"), F.avg("umidade").alias("media_umidade"),
                 F.avg("crescimento").alias("media_crescimento"), F.count("*").alias("dias"))
            .orderBy("cultura", "solo").toPandas())
    return rows


def course_prompt(stats, question=COURSE_QUESTION):
    """The prompt string the course sends to gpt-4o, built the same way."""
    lines = "Estatísticas de crescimento para o mês de Julho:\n"
    for r in stats.itertuples():
        lines += (f"Cultura: {r.cultura}, Solo: {r.solo}, "
                  f"Média de Temperatura: {r.media_temperatura:.2f}°C, "
                  f"Média de Umidade: {r.media_umidade:.2f}%, "
                  f"Média de Crescimento: {r.media_crescimento:.2f} cm/dia\n")
    return f"""
    Você está analisando um conjunto de dados sobre o crescimento de diferentes culturas agrícolas (milho, soja, trigo).
    Cada registro inclui variáveis como temperatura, umidade, tipo de solo e crescimento diário.

    Dados resumidos para análise:
    {lines}

    Baseado nesses dados, responda a pergunta abaixo fornecendo sugestões:
    {question}
    """


def course_regression(df, crops=("milho", "soja", "trigo")):
    """Per crop, OLS of growth on temperature, humidity, their squares and soil, fitted with Spark ML.

    The squares let a hump (an "ideal" temperature or humidity) show up if there is one.
    """
    from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
    from pyspark.ml.regression import LinearRegression
    from pyspark.sql import functions as F
    from scipy import stats

    df = (df.withColumn("temp_c", F.col("temperatura") - 25).withColumn("hum_c", F.col("umidade") - 55)
            .withColumn("temp2", F.col("temp_c") ** 2).withColumn("hum2", F.col("hum_c") ** 2))
    df = StringIndexer(inputCol="solo", outputCol="solo_i", stringOrderType="alphabetAsc").fit(df).transform(df)
    df = OneHotEncoder(inputCols=["solo_i"], outputCols=["solo_v"]).fit(df).transform(df)
    names = ["temp_c", "hum_c", "temp2", "hum2", "solo_v"]
    df = VectorAssembler(inputCols=names, outputCol="x").transform(df)
    out = []
    for crop in crops:
        sub = df.filter(F.col("cultura") == crop)
        m = LinearRegression(featuresCol="x", labelCol="crescimento", solver="normal").fit(sub)
        s = m.summary
        n, k = s.numInstances, len(m.coefficients)
        r2 = s.r2
        f = (r2 / k) / ((1 - r2) / (n - k - 1))
        out.append({"cultura": crop, "n": n, "r2": r2, "f_p": float(stats.f.sf(f, k, n - k - 1)),
                    "p_temp": s.pValues[0], "p_hum": s.pValues[1], "p_temp2": s.pValues[2], "p_hum2": s.pValues[3]})
    return pd.DataFrame(out)


def _binned(df):
    from pyspark.sql import functions as F

    # 4 temperature bands of 5 C and 5 humidity bands of 10 points, the ranges of the file
    return (df.withColumn("t_bin", F.least(F.floor((F.col("temperatura") - 15) / 5), F.lit(3)).cast("int"))
              .withColumn("h_bin", F.least(F.floor((F.col("umidade") - 30) / 10), F.lit(4)).cast("int")))


def cell_means(df):
    """Mean growth per crop and temperature x humidity cell: the table an "ideal conditions" answer is read from."""
    from pyspark.sql import functions as F

    return (_binned(df).groupBy("cultura", "t_bin", "h_bin")
            .agg(F.avg("crescimento").alias("mean"), F.count("*").alias("n"))
            .orderBy("cultura", "t_bin", "h_bin").toPandas()
            .assign(temp=lambda d: (15 + 5 * d.t_bin).astype(str) + "-" + (20 + 5 * d.t_bin).astype(str) + " °C",
                    hum=lambda d: (30 + 10 * d.h_bin).astype(str) + "-" + (40 + 10 * d.h_bin).astype(str) + "%"))


def best_cell_permutation(spark, df, n_perm=500, seed=9):
    """How far the best cell sits above the crop mean, against the same gap when growth is shuffled.

    The shuffles run in Spark: the table is replicated n_perm times and each copy
    gets growth values reassigned in random order within the crop.
    """
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    base = _binned(df).select("cultura", "t_bin", "h_bin", "crescimento")
    w = Window.partitionBy("cultura").orderBy(F.monotonically_increasing_id())
    base = base.withColumn("idx", F.row_number().over(w)).cache()
    values = base.select("cultura", F.col("idx").alias("pidx"), F.col("crescimento").alias("g"))
    reps = spark.range(n_perm).withColumnRenamed("id", "b")
    shuffled = (base.select("cultura", "t_bin", "h_bin", "idx").crossJoin(reps)
                .withColumn("key", F.rand(seed))
                .withColumn("pidx", F.row_number().over(Window.partitionBy("b", "cultura").orderBy("key")))
                .join(values, ["cultura", "pidx"]))

    def gap(frame, value, keys):
        cells = frame.groupBy(*keys, "t_bin", "h_bin").agg(F.avg(value).alias("m"))
        overall = frame.groupBy(*keys).agg(F.avg(value).alias("mu"))
        return (cells.groupBy(*keys).agg(F.max("m").alias("best"))
                .join(overall, keys).withColumn("gap", F.col("best") - F.col("mu")))

    observed = gap(base, "crescimento", ["cultura"]).toPandas().set_index("cultura")
    null = gap(shuffled, "g", ["b", "cultura"]).select("b", "cultura", "gap").toPandas()
    base.unpersist()
    out = []
    for crop, g in null.groupby("cultura"):
        obs = observed.loc[crop, "gap"]
        out.append({"cultura": crop, "gap": obs, "null_median": g["gap"].median(),
                    "null_p95": g["gap"].quantile(0.95), "p": (1 + (g["gap"] >= obs).sum()) / (1 + len(g))})
    return pd.DataFrame(out), null


def split_half(cells_first, cells_second):
    """The best cell of January to June, per crop, and where the same cell lands in July to December."""
    rows = []
    for crop, g1 in cells_first.groupby("cultura"):
        g2 = cells_second[cells_second.cultura == crop].set_index(["t_bin", "h_bin"])
        best = g1.loc[g1["mean"].idxmax()]
        key = (best.t_bin, best.h_bin)
        rank2 = g2["mean"].rank(ascending=False).loc[key]
        rows.append({"cultura": crop, "cell": f"{best.temp}, {best.hum}",
                     "first_gap": best["mean"] - g1["mean"].mean(),
                     "second_gap": g2.loc[key, "mean"] - g2["mean"].mean(),
                     "second_rank": int(rank2), "cells": len(g2)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- real yields

def load_real(spark, data=DATA):
    yields = spark.read.option("header", True).option("inferSchema", True).csv(str(Path(data) / "yields.csv.gz"))
    munis = spark.read.option("header", True).option("inferSchema", True).csv(str(Path(data) / "municipalities.csv"))
    climate = spark.read.option("header", True).option("inferSchema", True).csv(str(Path(data) / "climate.csv.gz"))
    return yields, munis, climate


def climate_anomalies(climate, base=BASE_YEARS):
    """Rain and max temperature minus the cell's own mean for that month over the base years."""
    from pyspark.sql import functions as F

    clim = (climate.filter(F.col("year").between(*base)).groupBy("lon", "lat", "month")
            .agg(F.avg("rain_mm_day").alias("rain_base"), F.avg("t_max").alias("tmax_base")))
    return (climate.join(clim, ["lon", "lat", "month"])
            .withColumn("rain_anom", F.col("rain_mm_day") - F.col("rain_base"))
            .withColumn("tmax_anom", F.col("t_max") - F.col("tmax_base"))
            .select("lon", "lat", "year", "month", "rain_mm_day", "rain_anom", "tmax_anom"))


def season_climate(anoms, windows=WINDOWS):
    """Mean anomaly over each crop's window, per grid cell and harvest year."""
    from pyspark.sql import functions as F

    parts = []
    for crop, months in windows.items():
        cond = None
        for offset, month in months:
            c = F.col("month") == month
            cond = c if cond is None else cond | c
        shift = F.lit(0)
        for offset, month in months:
            shift = F.when(F.col("month") == month, F.lit(-offset)).otherwise(shift)
        parts.append(anoms.filter(cond).withColumn("harvest", F.col("year") + shift)
                     .groupBy("lon", "lat", "harvest")
                     .agg(F.avg("rain_anom").alias("rain_anom"), F.avg("tmax_anom").alias("tmax_anom"),
                          F.avg("rain_mm_day").alias("rain_mm_day"), F.count("*").alias("months"))
                     .filter(F.col("months") == len(months)).drop("months")
                     .withColumn("crop", F.lit(crop)))
    out = parts[0]
    for p in parts[1:]:
        out = out.unionByName(p)
    return out.withColumnRenamed("lon", "cell_lon").withColumnRenamed("lat", "cell_lat").withColumnRenamed("harvest", "year")


def panel(yields, munis, season):
    """Municipality x crop x year with log yield and the season's climate at the nearest grid cell."""
    from pyspark.sql import functions as F

    return (yields.join(munis.select("code", "cell_lon", "cell_lat"), "code")
            .join(season, ["cell_lon", "cell_lat", "crop", "year"])
            .withColumn("log_yield", F.log("yield_kg_ha")))


def _trend_residuals(pdf):
    """Linear trend of log yield per municipality and crop; residual = anomaly. Needs 10 years."""
    if len(pdf) < 10:
        return pdf.iloc[:0].assign(anom=pd.Series(dtype=float))
    b = np.polyfit(pdf["year"], pdf["log_yield"], 1)
    return pdf.assign(anom=pdf["log_yield"] - np.polyval(b, pdf["year"]))


def _with(schema, *names):
    """Copy of a schema with extra double columns (StructType.add changes the schema in place)."""
    from pyspark.sql.types import DoubleType, StructField, StructType

    return StructType(list(schema.fields) + [StructField(n, DoubleType()) for n in names])


def detrended(panel_df):
    """Panel with the in-sample anomaly (log yield minus the municipality's own linear trend)."""
    schema = _with(panel_df.schema, "anom")
    with shipped_by_value():
        return panel_df.groupBy("code", "crop").applyInPandas(_trend_residuals, schema=schema)


def monthly_profile(det, anoms):
    """Correlation between the yield anomaly and each month's rain and max temperature anomaly.

    Months from July before the harvest year to December of it, per state and
    crop, pooled over municipality-years. Used to check the windows, not to pick them.
    """
    from pyspark.sql import functions as F

    keys = [(-1, m) for m in range(7, 13)] + [(0, m) for m in range(1, 13)]
    a = anoms.withColumnRenamed("lon", "cell_lon").withColumnRenamed("lat", "cell_lat")
    parts = []
    for offset, month in keys:
        sub = (a.filter(F.col("month") == month).withColumn("year", F.col("year") - offset)
               .select("cell_lon", "cell_lat", "year", F.col("rain_anom").alias("r_m"), F.col("tmax_anom").alias("t_m")))
        parts.append(det.select("state", "crop", "year", "cell_lon", "cell_lat", "anom")
                     .join(sub, ["cell_lon", "cell_lat", "year"])
                     .groupBy("state", "crop").agg(F.corr("anom", "r_m").alias("r_rain"), F.corr("anom", "t_m").alias("r_tmax"))
                     .withColumn("offset", F.lit(offset)).withColumn("month", F.lit(month)))
    out = parts[0]
    for p in parts[1:]:
        out = out.unionByName(p)
    return out.toPandas().sort_values(["state", "crop", "offset", "month"]).reset_index(drop=True)


def state_years(det):
    """Area-weighted mean anomaly and climate per state, crop and year: the 25 points inference rests on."""
    from pyspark.sql import functions as F

    w = F.col("planted_ha")
    return (det.groupBy("state", "crop", "year")
            .agg((F.sum(F.col("anom") * w) / F.sum(w)).alias("anom"),
                 (F.sum(F.col("rain_anom") * w) / F.sum(w)).alias("rain_anom"),
                 (F.sum(F.col("tmax_anom") * w) / F.sum(w)).alias("tmax_anom"),
                 (F.sum(F.col("yield_kg_ha") * w) / F.sum(w)).alias("yield_kg_ha"),
                 F.count("*").alias("municipalities"))
            .orderBy("state", "crop", "year").toPandas())


def year_level_effects(sy):
    """Per state and crop: yield change (%) per +1 mm/day of window rain and per +1 C of max temperature.

    One point per year, so the confidence interval does not pretend the
    municipalities of a year are independent draws.
    """
    import statsmodels.api as sm

    rows = []
    for (st, crop), g in sy.groupby(["state", "crop"]):
        row = {"state": st, "crop": crop, "years": len(g), "r_rain_tmax": g["rain_anom"].corr(g["tmax_anom"])}
        for var in ("rain_anom", "tmax_anom"):
            m = sm.OLS(g["anom"], sm.add_constant(g[var])).fit()
            lo, hi = m.conf_int(0.10).loc[var]
            key = var.split("_")[0]
            row.update({f"{key}_pct": 100 * m.params[var], f"{key}_lo": 100 * lo, f"{key}_hi": 100 * hi,
                        f"{key}_r": g["anom"].corr(g[var]), f"{key}_p": m.pvalues[var]})
        worst = g.loc[g["anom"].idxmin()]
        row.update({"worst_year": int(worst.year), "worst_pct": 100 * (np.exp(worst.anom) - 1),
                    "worst_rain_anom": worst.rain_anom, "worst_tmax_anom": worst.tmax_anom})
        rows.append(row)
    return pd.DataFrame(rows)


def within_year_slopes(det):
    """Inside each year, do the municipalities with less rain lose more? Slope per state, crop and year.

    The year effect (prices, a statewide pest, policy) is the same for every
    municipality of the state and drops out.
    """
    from pyspark.sql import functions as F

    g = det.groupBy("state", "crop", "year")
    stats = (g.agg(F.covar_samp("anom", "rain_anom").alias("cov"), F.var_samp("rain_anom").alias("var"),
                   F.corr("anom", "rain_anom").alias("r"), F.count("*").alias("n"))
             .withColumn("slope_pct", 100 * F.col("cov") / F.col("var"))
             .orderBy("state", "crop", "year").toPandas())
    return stats


# ---------------------------------------------------------------- backtest

def _fit_predict_trend(pdf):
    """For one municipality, crop and origin: trend fitted on the years before the origin."""
    origin = int(pdf["origin"].iloc[0])
    past = pdf[pdf["year"] < origin]
    if len(past) < MIN_PAST_YEARS or not (pdf["year"] == origin).any():
        return pdf.iloc[:0].assign(trend=pd.Series(dtype=float), last=pd.Series(dtype=float))
    b = np.polyfit(past["year"], past["log_yield"], 1)
    last = past.sort_values("year")["log_yield"].iloc[-1]
    return pdf.assign(trend=np.polyval(b, pdf["year"]), last=last)


def _climate_step(pdf):
    """Pooled regression of past residuals on the window's climate, applied to the origin year."""
    origin = int(pdf["origin"].iloc[0])
    past, now = pdf[pdf["year"] < origin], pdf[pdf["year"] == origin]
    X = np.column_stack([np.ones(len(past)), past["rain_anom"], past["tmax_anom"]])
    beta, *_ = np.linalg.lstsq(X, past["log_yield"] - past["trend"], rcond=None)
    Xn = np.column_stack([np.ones(len(now)), now["rain_anom"], now["tmax_anom"]])
    return now.assign(climate=now["trend"] + Xn @ beta, b_rain=beta[1], b_tmax=beta[2])


def backtest(spark, panel_df, origins=ORIGINS):
    """One-year-ahead estimate for every origin: naive (last year), trend, trend + season climate.

    The climate of the window is known by the end of February (October for
    wheat), months before IBGE closes the harvest numbers, so this is an
    estimate made during the season, not a forecast made at planting.
    """
    from pyspark.sql import functions as F
    o = spark.createDataFrame([(int(t),) for t in origins], ["origin"])
    rep = panel_df.crossJoin(o).filter(F.col("year") <= F.col("origin"))
    s1 = _with(rep.schema, "trend", "last")
    s2 = _with(s1, "climate", "b_rain", "b_tmax")
    with shipped_by_value():
        trended = rep.groupBy("code", "crop", "origin").applyInPandas(_fit_predict_trend, schema=s1)
        pred = trended.groupBy("state", "crop", "origin").applyInPandas(_climate_step, schema=s2)
    return pred.select("state", "crop", "origin", "code", "planted_ha", "yield_kg_ha",
                       F.exp("last").alias("naive"), F.exp("trend").alias("trend"),
                       F.exp("climate").alias("climate"), "rain_anom", "tmax_anom", "b_rain", "b_tmax").toPandas()


def backtest_scores(pred):
    """State yield (area-weighted) per origin and the absolute % error of each estimate."""
    models = ["naive", "trend", "climate"]
    rows = []
    for (st, crop, t), g in pred.groupby(["state", "crop", "origin"]):
        w = g["planted_ha"]
        actual = (g["yield_kg_ha"] * w).sum() / w.sum()
        row = {"state": st, "crop": crop, "origin": t, "actual": actual, "municipalities": len(g)}
        for m in models:
            est = (g[m] * w).sum() / w.sum()
            row[m] = est
            row[f"ape_{m}"] = 100 * abs(est / actual - 1)
        rows.append(row)
    per_year = pd.DataFrame(rows)
    summary = (per_year.groupby(["state", "crop"])
               .agg(origins=("origin", "size"), first_origin=("origin", "min"), last_origin=("origin", "max"),
                    mape_naive=("ape_naive", "mean"),
                    mape_trend=("ape_trend", "mean"), mape_climate=("ape_climate", "mean"))
               .reset_index())
    wins = per_year.assign(win=per_year.ape_climate < per_year.ape_trend).groupby(["state", "crop"])["win"].sum()
    summary["climate_wins"] = summary.set_index(["state", "crop"]).index.map(wins).astype(int)
    return per_year, summary


# ---------------------------------------------------------------- charts

INK = "#191919"
MUTED = "#666666"
CONTEXT = "#b4b4b4"
HIGHLIGHT = "#257de0"
SECOND = "#f47230"
CROP_LABEL = {"milho": "Milho", "soja": "Soja", "trigo": "Trigo"}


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


def br(x, decimals=1):
    s = f"{x:,.{decimals}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")
