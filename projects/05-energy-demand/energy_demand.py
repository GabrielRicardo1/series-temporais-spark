"""Monthly electricity demand of the food industry: data, models, backtest and the per-state run on Spark.

Only numpy, pandas and statsmodels are imported at module level (pmdarima and
pyspark inside the functions that need them), so the job in jobs/ runs on the
cluster image, which has this folder but not the repo's tslib.
"""
import warnings
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RAW = HERE.parent.parent / "data" / "raw"

# EPE open data: monthly consumption billed by distributors, by CNAE division and state (MWh).
EPE_URL = ("https://www.epe.gov.br/sites-pt/publicacoes-dados-abertos/dados-abertos/"
           "Documents/Dados_abertos_Consumo_Mensal.xlsx")
EPE_SHEET = "SETOR INDUSTRIAL POR UF"
FOOD_DIVISION = "10"  # Fabricação de produtos alimentícios

# Open-Meteo historical weather API (ERA5 reanalysis), one point per state capital.
OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
CAPITALS = {
    "AC": (-9.97, -67.81), "AL": (-9.67, -35.74), "AM": (-3.12, -60.02), "AP": (0.03, -51.07),
    "BA": (-12.97, -38.51), "CE": (-3.73, -38.53), "DF": (-15.79, -47.88), "ES": (-20.32, -40.34),
    "GO": (-16.69, -49.26), "MA": (-2.53, -44.30), "MG": (-19.92, -43.94), "MS": (-20.47, -54.62),
    "MT": (-15.60, -56.10), "PA": (-1.46, -48.50), "PB": (-7.12, -34.86), "PE": (-8.05, -34.88),
    "PI": (-5.09, -42.80), "PR": (-25.43, -49.27), "RJ": (-22.91, -43.17), "RN": (-5.79, -35.21),
    "RO": (-8.76, -63.90), "RR": (2.82, -60.67), "RS": (-30.03, -51.23), "SC": (-27.60, -48.55),
    "SE": (-10.91, -37.07), "SP": (-23.55, -46.63), "TO": (-10.18, -48.33),
}

M = 12
HEADERS = {"User-Agent": "series-temporais-study/0.1"}


# ---------------------------------------------------------------- course data

def load_course(name="course_temperature.csv"):
    """The course CSVs: monthly ConsumoEnergia (and Temperatura) from 2014 to 2024."""
    df = pd.read_csv(DATA / name, parse_dates=["Data"], index_col="Data")
    df.index = pd.DatetimeIndex(df.index, freq="MS")
    return df


def month_anova(y):
    """F test of 'the monthly means are all equal' (one-way ANOVA on calendar month)."""
    from scipy import stats

    y = pd.Series(y)
    groups = [g.to_numpy() for _, g in y.groupby(y.index.month)]
    res = stats.f_oneway(*groups)
    return float(res.statistic), float(res.pvalue)


def whiteness_table(df):
    """Ljung-Box, month ANOVA, annual cycle and trend for each column.

    annual_p is the joint F test of a 12-month sine and cosine with the trend in
    the model; unlike the ANOVA it only reacts to a smooth yearly wave.
    """
    import statsmodels.api as sm
    from statsmodels.stats.diagnostic import acorr_ljungbox

    rows = []
    for col in df.columns:
        y = df[col].astype(float)
        lb = acorr_ljungbox(y, lags=[12, 24])
        f, p_month = month_anova(y)
        t = np.arange(len(y))
        X = sm.add_constant(np.c_[t, np.sin(2 * np.pi * t / M), np.cos(2 * np.pi * t / M)])
        fit = sm.OLS(y.to_numpy(), X).fit()
        annual = fit.f_test(np.eye(4)[2:])
        rows.append({"series": col, "mean": y.mean(), "std": y.std(),
                     "ljung_box_p12": lb["lb_pvalue"].iloc[0],
                     "ljung_box_p24": lb["lb_pvalue"].iloc[1],
                     "month_p": p_month, "annual_amplitude": float(np.hypot(*fit.params[2:])),
                     "annual_p": float(annual.pvalue),
                     "slope_per_year": fit.params[1] * 12, "slope_p": fit.pvalues[1]})
    return pd.DataFrame(rows).set_index("series")


def temperature_effect(df):
    """OLS of consumption on temperature: slope per degree, its p-value and R²."""
    import statsmodels.api as sm

    fit = sm.OLS(df["ConsumoEnergia"].to_numpy(),
                 sm.add_constant(df["Temperatura"].to_numpy())).fit()
    return {"slope": float(fit.params[1]), "p": float(fit.pvalues[1]), "r2": float(fit.rsquared)}


# ---------------------------------------------------------------- public data

def _cached(url, name, params=None, refresh=False):
    import requests

    path = RAW / name
    if path.exists() and not refresh:
        return path.read_bytes()
    resp = requests.get(url, params=params, headers=HEADERS, timeout=180)
    resp.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(resp.content)
    return resp.content


def parse_epe(xlsx, division=FOOD_DIVISION):
    """Long table (month, uf, mwh) of one CNAE division from the EPE workbook.

    The sector names come with broken accents in the file, so the division is
    matched by its code prefix.
    """
    df = pd.read_excel(xlsx, sheet_name=EPE_SHEET)
    df = df[df["SetorIndustrial"].str.startswith(f"{division} -")]
    out = pd.DataFrame({"month": pd.to_datetime(df["DataExcel"]).dt.to_period("M").dt.to_timestamp(),
                        "uf": df["UF"].str.strip(), "mwh": df["Consumo"].astype(float)})
    return out.sort_values(["uf", "month"]).reset_index(drop=True)


def download_epe(path=DATA / "epe_food_uf.csv", refresh=False):
    """Fetch the EPE workbook (about 14 MB, cached in data/raw) and rewrite the snapshot."""
    content = _cached(EPE_URL, "epe_consumo_mensal.xlsx", refresh=refresh)
    long = parse_epe(BytesIO(content))
    long.assign(month=long["month"].dt.strftime("%Y-%m")).to_csv(path, index=False,
                                                                float_format="%.3f")
    return long


def parse_open_meteo(payload, ufs):
    """Monthly mean of the daily mean temperature, one column per state."""
    if isinstance(payload, dict):
        payload = [payload]
    cols = {}
    for uf, loc in zip(ufs, payload):
        daily = loc["daily"]
        s = pd.Series(daily["temperature_2m_mean"], index=pd.to_datetime(daily["time"]),
                      dtype=float)
        cols[uf] = s.resample("MS").mean()
    return pd.DataFrame(cols)


def download_temperature(start="2012-01-01", end="2026-11-30",
                         path=DATA / "temperature_uf.csv", refresh=False):
    import json

    ufs = sorted(CAPITALS)
    params = {"latitude": ",".join(str(CAPITALS[u][0]) for u in ufs),
              "longitude": ",".join(str(CAPITALS[u][1]) for u in ufs),
              "start_date": start, "end_date": end, "daily": "temperature_2m_mean",
              "timezone": "America/Sao_Paulo"}
    content = _cached(OPEN_METEO_URL, f"open_meteo_capitals_{start}_{end}.json",
                      params=params, refresh=refresh)
    wide = parse_open_meteo(json.loads(content), ufs)
    long = wide.stack().rename("temp_c").rename_axis(["month", "uf"]).reset_index()
    long.assign(month=long["month"].dt.strftime("%Y-%m")).to_csv(path, index=False,
                                                                float_format="%.2f")
    return long


def _wide(path, value):
    df = pd.read_csv(path)
    df["month"] = pd.to_datetime(df["month"], format="%Y-%m")
    wide = df.pivot(index="month", columns="uf", values=value).sort_index()
    wide.index = pd.DatetimeIndex(wide.index, freq="MS")
    wide.columns.name = None
    return wide


def load_food(path=DATA / "epe_food_uf.csv"):
    """Monthly MWh of the food industry, one column per state, plus BR (their sum)."""
    wide = _wide(path, "mwh")
    wide["BR"] = wide.sum(axis=1)  # AM, PI and RR have empty months; together under 1% of the total
    return wide


def load_temperature(path=DATA / "temperature_uf.csv"):
    return _wide(path, "temp_c")


def complete_states(food, min_mwh=5_000):
    """States with no gaps and an average above min_mwh a month (about 7 MWavg)."""
    ok = food.drop(columns="BR").notna().all() & (food.drop(columns="BR").mean() > min_mwh)
    return sorted(ok[ok].index)


def temperature_anomaly(temp, until=None):
    """Temperature minus its calendar-month mean, the mean taken up to `until` only."""
    temp = pd.Series(temp, dtype=float)
    base = temp if until is None else temp.loc[:until]
    clim = base.groupby(base.index.month).mean()
    return temp - clim.reindex(temp.index.month).to_numpy()


# ---------------------------------------------------------------- forecasters
#
# All work on log MWh and take (history, horizon) like tslib.validation.backtest.
# The ones with an exogenous variable take the whole exogenous array up front and
# use len(history) to know where the origin is.

def snaive(history, horizon):
    history = np.asarray(history, dtype=float)
    return np.resize(history[-M:], horizon)


def holt_winters(history, horizon):
    from statsmodels.tsa.holtwinters import ExponentialSmoothing

    y = np.log(np.asarray(history, dtype=float))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ExponentialSmoothing(y, trend="add", damped_trend=True, seasonal="add",
                                   seasonal_periods=M).fit()
    return np.exp(fit.forecast(horizon))


def _sarimax(y, order, seasonal_order, exog=None):
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SARIMAX(y, exog=exog, order=order, seasonal_order=seasonal_order).fit(disp=False)


AIRLINE = ((0, 1, 1), (0, 1, 1, M))


def airline(history, horizon):
    """SARIMA(0,1,1)(0,1,1,12) on log MWh."""
    fit = _sarimax(np.log(np.asarray(history, dtype=float)), *AIRLINE)
    return np.exp(fit.forecast(horizon))


def auto_sarima_order(y_log, **kw):
    """Order chosen by AIC with pmdarima, as in the course (stepwise, to keep it fast)."""
    import pmdarima as pm

    opts = dict(seasonal=True, m=M, information_criterion="aic", stepwise=True,
                max_p=3, max_q=3, max_P=2, max_Q=2, error_action="ignore",
                suppress_warnings=True)
    opts.update(kw)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = pm.auto_arima(y_log, **opts)
    return model


def auto_sarima(history, horizon):
    model = auto_sarima_order(np.log(np.asarray(history, dtype=float)))
    return np.exp(model.predict(horizon))


def airline_with(exog, future="climatology"):
    """Airline model plus the temperature anomaly as a regressor.

    future="climatology": the forecast months get anomaly 0, the only thing known
    at the origin. future="actual": the observed temperature of those months,
    which no one has at the origin; it measures the most temperature could add.
    """
    temp = pd.Series(exog, dtype=float)

    def forecaster(history, horizon):
        n = len(history)
        anom = temperature_anomaly(temp.iloc[:n + horizon], until=temp.index[n - 1])
        x_hist = anom.iloc[:n].to_numpy()[:, None]
        if future == "actual":
            x_future = anom.iloc[n:n + horizon].to_numpy()[:, None]
        else:
            x_future = np.zeros((horizon, 1))
        fit = _sarimax(np.log(np.asarray(history, dtype=float)), *AIRLINE, exog=x_hist)
        return np.exp(fit.forecast(horizon, exog=x_future))

    return forecaster


MODEL_NAMES = ["snaive", "holt_winters", "airline", "auto_sarima"]


def forecasters(temp=None, auto=True):
    fns = {"snaive": snaive, "holt_winters": holt_winters, "airline": airline}
    if auto:
        fns["auto_sarima"] = auto_sarima
    if temp is not None:
        fns["airline_temp"] = airline_with(temp, "climatology")
        fns["airline_temp_actual"] = airline_with(temp, "actual")
    return fns


# ---------------------------------------------------------------- backtest

def origins(n, initial, horizon, step):
    return list(range(initial, n - horizon + 1, step))


def run_backtest(y, fns, initial, horizon=12, step=3):
    """Expanding-window backtest, the same loop as tslib.validation.backtest.

    Kept here so the Spark job does not need tslib on the cluster; the tests
    check that both give the same rows. Adds `scale`, the in-sample MAE of the
    seasonal naive up to the origin, so MASE can be averaged over origins.
    """
    y = pd.Series(y, dtype=float)
    values = y.to_numpy()
    rows = []
    for o in origins(len(values), initial, horizon, step):
        history = values[:o]
        scale = float(np.mean(np.abs(history[M:] - history[:-M])))
        for name, fn in fns.items():
            pred = np.asarray(fn(history, horizon), dtype=float)
            for h in range(horizon):
                rows.append({"origin": y.index[o - 1], "date": y.index[o + h], "h": h + 1,
                             "model": name, "actual": values[o + h], "forecast": pred[h],
                             "scale": scale})
    return pd.DataFrame(rows)


def summarize(results, by=("model",)):
    """MAPE (%), MASE and how often each model beats the seasonal naive at the same point."""
    r = results.copy()
    r["ape"] = 100 * (r["forecast"] - r["actual"]).abs() / r["actual"]
    r["ase"] = (r["forecast"] - r["actual"]).abs() / r["scale"]
    # the reference is matched on everything that identifies a forecast, uf included
    keys = [k for k in by if k != "model"]
    if "uf" in r.columns and "uf" not in keys:
        keys.append("uf")
    base = (r[r["model"] == "snaive"].set_index([*keys, "origin", "h"])["ape"]
            .rename("ape_snaive"))
    r = r.join(base, on=[*keys, "origin", "h"])
    r["win"] = r["ape"] < r["ape_snaive"]
    return r.groupby(list(by)).agg(mape=("ape", "mean"), mase=("ase", "mean"),
                                   win_vs_snaive=("win", "mean"))


# ---------------------------------------------------------------- final forecast

def forecast(y, horizon, alpha=0.2):
    """Airline model on the whole series: point forecast and a (1 - alpha) interval in MWh."""
    fit = _sarimax(np.log(pd.Series(y, dtype=float)), *AIRLINE)
    fc = fit.get_forecast(horizon)
    ci = fc.conf_int(alpha=alpha)
    idx = pd.date_range(y.index[-1] + pd.offsets.MonthBegin(), periods=horizon, freq="MS")
    return pd.DataFrame({"forecast": np.exp(np.asarray(fc.predicted_mean)),
                         "lower": np.exp(np.asarray(ci)[:, 0]),
                         "upper": np.exp(np.asarray(ci)[:, 1])}, index=idx)


def interval_coverage(y, initial, horizon=12, step=3, alpha=0.2):
    """Share of backtest months inside the airline model's (1 - alpha) interval."""
    y = pd.Series(y, dtype=float)
    rows = []
    for o in origins(len(y), initial, horizon, step):
        fc = forecast(y.iloc[:o], horizon, alpha)
        actual = y.iloc[o:o + horizon].to_numpy()
        rows.append(pd.DataFrame({"origin": y.index[o - 1], "h": np.arange(1, horizon + 1),
                                  "inside": (actual >= fc["lower"].to_numpy())
                                  & (actual <= fc["upper"].to_numpy())}))
    return pd.concat(rows, ignore_index=True)


# ---------------------------------------------------------------- Spark

BACKTEST_SCHEMA = ("uf string, origin date, date date, h int, model string, "
                   "actual double, forecast double, scale double")


def to_long(spark, food, temp, states):
    """One row per (uf, month) with MWh and temperature, as a Spark DataFrame."""
    f = food[states].stack().rename("mwh")
    t = temp[states].reindex(food.index).stack().rename("temp_c")
    pdf = pd.concat([f, t], axis=1).rename_axis(["month", "uf"]).reset_index()
    pdf["month"] = pdf["month"].dt.date
    return spark.createDataFrame(pdf, "month date, uf string, mwh double, temp_c double")


def _ship_this_module():
    """Pickle this module's functions by value, so the executors do not need the
    project folder on their path (pytest from the repo root, cluster nodes)."""
    import sys

    from pyspark import cloudpickle

    cloudpickle.register_pickle_by_value(sys.modules[__name__])


def state_backtest(spark_df, initial, horizon=12, step=3, auto=True, partitions=None):
    """Backtest every state in parallel: one pandas group per state on the executors."""
    _ship_this_module()

    def per_state(pdf):
        pdf = pdf.sort_values("month")
        idx = pd.DatetimeIndex(pd.to_datetime(pdf["month"]), freq="MS")
        y = pd.Series(pdf["mwh"].to_numpy(), index=idx)
        temp = pd.Series(pdf["temp_c"].to_numpy(), index=idx)
        res = run_backtest(y, forecasters(temp, auto=auto), initial, horizon, step)
        res.insert(0, "uf", pdf["uf"].iloc[0])
        res["origin"] = res["origin"].dt.date
        res["date"] = res["date"].dt.date
        return res

    df = spark_df.repartition(partitions, "uf") if partitions else spark_df
    return df.groupBy("uf").applyInPandas(per_state, schema=BACKTEST_SCHEMA)


# ---------------------------------------------------------------- notebooks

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
