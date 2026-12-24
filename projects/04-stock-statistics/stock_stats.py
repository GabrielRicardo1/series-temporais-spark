"""Daily stock prices: loading, the course's test scripts, tests on returns and Granger causality."""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.stattools import acf, adfuller, kpss, q_stat

DATA = Path(__file__).resolve().parent / "data"

# Same window as projeto4-v1..v3.py. yfinance treats `end` as exclusive: the last day is 2023-06-29.
COURSE_START = "2013-06-30"
COURSE_END = "2023-06-30"
MARKET = "SPY"
# Dow Jones members in 2025, not in 2013: the list carries survivorship bias
# (NVDA, AMZN and SHW joined the index after the window ends).
DOW30 = ["AAPL", "AMGN", "AMZN", "AXP", "BA", "CAT", "CRM", "CSCO", "CVX", "DIS",
         "GS", "HD", "HON", "IBM", "JNJ", "JPM", "KO", "MCD", "MMM", "MRK",
         "MSFT", "NKE", "NVDA", "PG", "SHW", "TRV", "UNH", "V", "VZ", "WMT"]
TRADING_DAYS = 252


# ---------------------------------------------------------------- data

def download(tickers, start=COURSE_START, end=COURSE_END):
    """Close and Adj Close from Yahoo Finance, one wide frame per field (needs network)."""
    import yfinance as yf

    raw = yf.download(list(tickers), start=start, end=end, auto_adjust=False,
                      progress=False, group_by="column")
    out = {}
    for field in ("Close", "Adj Close"):
        wide = raw[field].copy()
        wide.index.name = "date"
        wide.columns.name = None
        out[field] = wide
    return out


def refresh_snapshot(path=DATA):
    """Rebuild data/close.csv (course tickers) and data/adj_close.csv (Dow 30 + SPY)."""
    fields = download(DOW30 + [MARKET])
    adj = fields["Adj Close"][DOW30 + [MARKET]]
    adj.to_csv(path / "adj_close.csv", date_format="%Y-%m-%d", float_format="%.7g")
    fields["Close"][["MSFT", "AAPL"]].to_csv(path / "close.csv", date_format="%Y-%m-%d",
                                             float_format="%.7g")


def load_prices(kind="adj_close", path=DATA):
    """kind='close' is the column the course uses (split-adjusted only); 'adj_close' also adjusts dividends."""
    df = pd.read_csv(path / f"{kind}.csv", index_col="date", parse_dates=["date"])
    return df.sort_index()


def log_returns(prices):
    return np.log(prices).diff().iloc[1:]


# ---------------------------------------------------------------- single tests

def anderson_normal(x):
    """Anderson-Darling statistic and p-value against the normal (interpolated, between 0.01 and 0.15)."""
    x = np.asarray(x, dtype=float)
    try:
        res = stats.anderson(x, dist="norm", method="interpolate")
        return float(res.statistic), float(res.pvalue)
    except TypeError:  # scipy < 1.17 only gives critical values
        res = stats.anderson(x, dist="norm")
        levels = res.significance_level / 100
        p = np.interp(res.statistic, res.critical_values, levels)
        return float(res.statistic), float(p)


def adf_test(x, regression="c"):
    """ADF statistic and p-value, lag chosen by AIC."""
    with warnings.catch_warnings():  # statsmodels 0.15 warns about the tuple it returns
        warnings.simplefilter("ignore", FutureWarning)
        res = adfuller(np.asarray(x, dtype=float), regression=regression)
    return float(res[0]), float(res[1])


def kpss_test(x, regression="c"):
    """KPSS statistic and p-value. statsmodels only interpolates between 0.01 and 0.10."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stat, p, *_ = kpss(np.asarray(x, dtype=float), regression=regression, nlags="auto")
    return float(stat), float(p)


def phillips_perron(x, trend="c"):
    from arch.unitroot import PhillipsPerron

    pp = PhillipsPerron(np.asarray(x, dtype=float), trend=trend)
    return float(pp.stat), float(pp.pvalue)


def course_tests(close):
    """The tests of projeto4-v1.py and v2.py run the way the course runs them, on the Close price."""
    x = np.asarray(close, dtype=float)
    half = len(x) // 2
    rows = []
    sw = stats.shapiro(x)
    rows.append(("Shapiro-Wilk", sw.statistic, sw.pvalue))
    rows.append(("Anderson-Darling", *anderson_normal(x)))
    lev = stats.levene(x[:half], x[half:])
    rows.append(("Levene, 1st half x 2nd half", lev.statistic, lev.pvalue))
    rows.append(("ADF", *adf_test(x)))
    rows.append(("KPSS", *kpss_test(x)))
    rows.append(("Phillips-Perron", *phillips_perron(x)))
    lb_stat, lb_p = q_stat(acf(x, fft=False, nlags=40), len(x))
    rows.append(("Ljung-Box, lag 40", lb_stat[-1], lb_p[-1]))
    return pd.DataFrame(rows, columns=["test", "statistic", "p_value"]).set_index("test")


def return_tests(prices):
    """Distribution, stationarity, autocorrelation and volatility tests for one price series.

    Unit root tests go on the log price (with trend) and on the log return; everything
    else goes on the log return.
    """
    prices = pd.Series(prices).dropna()
    logp = np.log(prices)
    r = logp.diff().dropna()
    by_year = [g.to_numpy() for _, g in r.groupby(r.index.year) if len(g) > 20]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lb = acorr_ljungbox(r, lags=[5])
        lb_sq = acorr_ljungbox(r ** 2, lags=[5])
        arch_lm = het_arch(r, nlags=5)
    out = {
        "n": len(r),
        "ann_return": float(r.mean() * TRADING_DAYS),
        "ann_vol": float(r.std() * np.sqrt(TRADING_DAYS)),
        "skew": float(r.skew()),
        "excess_kurtosis": float(r.kurt()),
        "shapiro_p": float(stats.shapiro(r).pvalue),
        "jarque_bera_p": float(stats.jarque_bera(r).pvalue),
        "adf_logp_p": adf_test(logp, "ct")[1],
        "kpss_logp_p": kpss_test(logp, "ct")[1],
        "adf_ret_p": adf_test(r)[1],
        "kpss_ret_p": kpss_test(r)[1],
        "pp_ret_p": phillips_perron(r)[1],
        "acf1": float(r.autocorr(1)),
        "ljung_box5_p": float(lb["lb_pvalue"].iloc[0]),
        "ljung_box5_sq_p": float(lb_sq["lb_pvalue"].iloc[0]),
        "arch_lm5_p": float(arch_lm[1]),
        "levene_years_p": float(stats.levene(*by_year).pvalue),
    }
    return out


# ---------------------------------------------------------------- Granger

def lag_frame(df, columns, lags):
    return pd.concat({f"{c}_l{i}": df[c].shift(i) for c in columns for i in range(1, lags + 1)},
                     axis=1)


def granger_test(df, y, x, lags=1, controls=(), cov_type="nonrobust"):
    """Wald test that the lags of x add nothing to a regression of y on its own lags (and controls' lags).

    With cov_type='nonrobust' and no controls this is the ssr F test of
    statsmodels' grangercausalitytests. 'HC3' keeps the test valid when the
    variance changes over time, as it does in daily returns.
    """
    cols = [y, x, *controls]
    X = lag_frame(df, cols, lags)
    d = pd.concat([df[y], X], axis=1).dropna()
    fit = sm.OLS(d[y], sm.add_constant(d.drop(columns=y))).fit(cov_type=cov_type)
    hyp = ", ".join(f"{x}_l{i} = 0" for i in range(1, lags + 1))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        w = fit.wald_test(hyp, scalar=True, use_f=True)
    return float(w.statistic), float(w.pvalue)


def granger_table(df, pairs, lags=(1, 2, 3, 4, 5), controls=(), cov_type="nonrobust"):
    """p-values of granger_test for (y, x) pairs, one row per pair and one column per lag order."""
    rows = {}
    for y, x in pairs:
        rows[f"{x} -> {y}"] = {p: granger_test(df, y, x, p, controls, cov_type)[1] for p in lags}
    return pd.DataFrame(rows).T.rename_axis("pair")


def bh_reject(pvalues, alpha=0.05):
    """Benjamini-Hochberg: which hypotheses survive at a false discovery rate of alpha."""
    reject, adjusted, *_ = multipletests(np.asarray(pvalues, dtype=float), alpha=alpha,
                                         method="fdr_bh")
    return reject, adjusted


def lag_regression_forecaster(df, y, regressors, lags=1):
    """One-step forecaster for tslib.validation.backtest.

    backtest only hands over the history of y; its length says where the origin
    is, so the regressors are cut at the same point. OLS is refitted at each origin.
    """
    cols = list(regressors)
    X_all = sm.add_constant(lag_frame(df, cols, lags), has_constant="add").to_numpy()
    y_all = df[y].to_numpy(dtype=float)

    def forecast(history, horizon):
        if horizon != 1:
            raise ValueError("one step ahead only")
        n = len(history)
        X, target = X_all[lags:n], y_all[lags:n]
        beta, *_ = np.linalg.lstsq(X, target, rcond=None)
        return np.array([X_all[n] @ beta])

    return forecast


def diebold_mariano(actual, f1, f2):
    """One-step Diebold-Mariano test on squared errors. Negative statistic: f1 is more accurate."""
    actual = np.asarray(actual, dtype=float)
    d = (actual - np.asarray(f1)) ** 2 - (actual - np.asarray(f2)) ** 2
    stat = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    return float(stat), float(2 * stats.norm.sf(abs(stat)))


# ---------------------------------------------------------------- Spark

BATTERY_SCHEMA = ", ".join(
    ["ticker string", "n long"]
    + [f"{c} double" for c in ["ann_return", "ann_vol", "skew", "excess_kurtosis", "shapiro_p",
                               "jarque_bera_p", "adf_logp_p", "kpss_logp_p", "adf_ret_p",
                               "kpss_ret_p", "pp_ret_p", "acf1", "ljung_box5_p",
                               "ljung_box5_sq_p", "arch_lm5_p", "levene_years_p"]])

GRANGER_SCHEMA = "y string, x string, f double, p double, f_market double, p_market double"


def to_long(spark, wide):
    """Wide price frame (date x ticker) as a Spark DataFrame with columns date, ticker, price."""
    long = (wide.rename_axis("date").reset_index()
            .melt(id_vars="date", var_name="ticker", value_name="price").dropna())
    long["date"] = pd.to_datetime(long["date"]).dt.date
    return spark.createDataFrame(long, "date date, ticker string, price double")


def spark_returns(sdf):
    """Daily log return per ticker with a window function, first day of each ticker dropped."""
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    w = Window.partitionBy("ticker").orderBy("date")
    return (sdf.withColumn("ret", F.log("price") - F.log(F.lag("price").over(w)))
            .dropna(subset=["ret"]))


def spark_summary(returns):
    """Per-ticker moments of the log returns, annualised where it makes sense."""
    from pyspark.sql import functions as F

    return (returns.groupBy("ticker")
            .agg(F.count("ret").alias("n"),
                 (F.mean("ret") * TRADING_DAYS).alias("ann_return"),
                 (F.stddev("ret") * F.sqrt(F.lit(TRADING_DAYS))).alias("ann_vol"),
                 F.min("ret").alias("worst_day"),
                 F.max("ret").alias("best_day"),
                 F.skewness("ret").alias("skew"),
                 F.kurtosis("ret").alias("excess_kurtosis"))
            .orderBy("ticker"))


def _ship_this_module():
    """Send this module's functions to the executors by value, so the workers do not
    need the project folder on their path (pytest from the repo root, cluster nodes)."""
    import sys

    from pyspark import cloudpickle

    cloudpickle.register_pickle_by_value(sys.modules[__name__])


def _battery_group(pdf):
    pdf = pdf.sort_values("date")
    prices = pd.Series(pdf["price"].to_numpy(), index=pd.to_datetime(pdf["date"]))
    row = {"ticker": pdf["ticker"].iloc[0], **return_tests(prices)}
    return pd.DataFrame([row])


def spark_battery(prices_sdf):
    """return_tests for every ticker, one pandas group per ticker on the executors."""
    _ship_this_module()
    return prices_sdf.groupBy("ticker").applyInPandas(_battery_group, BATTERY_SCHEMA)


def spark_pairwise_granger(spark, returns_wide, lags=1, market=MARKET, partitions=8):
    """HC3 Granger test for every ordered pair of tickers, with and without the market's lags.

    The returns matrix is small (a few thousand rows), so it travels inside the
    function closure and the pairs are what gets split across the cluster.
    """
    _ship_this_module()
    tickers = [c for c in returns_wide.columns if c != market]
    pairs = pd.DataFrame([(y, x) for y in tickers for x in tickers if y != x], columns=["y", "x"])
    data = returns_wide.copy()

    def run(batches):
        for batch in batches:
            rows = []
            for y, x in zip(batch["y"], batch["x"]):
                f, p = granger_test(data, y, x, lags, cov_type="HC3")
                fm, pm = granger_test(data, y, x, lags, controls=(market,), cov_type="HC3")
                rows.append((y, x, f, p, fm, pm))
            yield pd.DataFrame(rows, columns=["y", "x", "f", "p", "f_market", "p_market"])

    sdf = spark.createDataFrame(pairs).repartition(partitions)
    return sdf.mapInPandas(run, GRANGER_SCHEMA)


# ---------------------------------------------------------------- charts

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
