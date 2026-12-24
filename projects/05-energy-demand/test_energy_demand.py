import sys
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import energy_demand as ed
from tslib.validation import backtest


@pytest.fixture(scope="module")
def food():
    return ed.load_food()


@pytest.fixture(scope="module")
def temp():
    return ed.load_temperature()


def test_course_series_have_no_structure():
    df = ed.load_course()
    assert len(df) == 132 and df.index[0] == pd.Timestamp("2014-01-01")
    table = ed.whiteness_table(df)
    cons = table.loc["ConsumoEnergia"]
    assert (cons[["ljung_box_p12", "ljung_box_p24", "month_p", "annual_p", "slope_p"]] > 0.05).all()
    assert table.loc["Temperatura", "annual_p"] > 0.05  # no yearly cycle in the temperature
    assert ed.temperature_effect(df)["p"] > 0.05
    uni = ed.whiteness_table(ed.load_course("course_univariate.csv")).iloc[0]
    assert (uni[["ljung_box_p12", "ljung_box_p24", "month_p", "annual_p", "slope_p"]] > 0.05).all()
    # the temperature is centred on 20 with sd 5, the numbers the course script simulates
    assert table.loc["Temperatura", "mean"] == pytest.approx(20, abs=0.5)
    assert table.loc["Temperatura", "std"] == pytest.approx(5, abs=0.3)


def test_parse_epe_keeps_division_10_only():
    df = pd.DataFrame({
        "Data": [20240101, 20240101, 20240201],
        "DataExcel": pd.to_datetime(["2024-01-01", "2024-01-01", "2024-02-01"]),
        "SetorIndustrial": ["10 - FABRICA\ufffd\ufffdO DE PRODUTOS ALIMENT\ufffdCIOS",
                            "11 - FABRICA\ufffd\ufffdO DE BEBIDAS",
                            "10 - FABRICA\ufffd\ufffdO DE PRODUTOS ALIMENT\ufffdCIOS"],
        "UF": ["SP", "SP", "SP "], "Regiao": ["Sudeste"] * 3, "Consumo": [10.5, 99.0, 11.0]})
    buf = BytesIO()
    with pd.ExcelWriter(buf) as xl:
        df.to_excel(xl, sheet_name=ed.EPE_SHEET, index=False)
    buf.seek(0)
    out = ed.parse_epe(buf)
    assert out["mwh"].tolist() == [10.5, 11.0] and set(out["uf"]) == {"SP"}


def test_parse_open_meteo_monthly_mean():
    payload = [{"daily": {"time": ["2024-01-30", "2024-01-31", "2024-02-01"],
                          "temperature_2m_mean": [20.0, 22.0, 30.0]}}]
    wide = ed.parse_open_meteo(payload, ["SP"])
    assert wide["SP"].tolist() == [21.0, 30.0]


def test_snapshots_are_complete(food, temp):
    assert food.index[0] == pd.Timestamp("2012-01-01")
    assert food.index.freqstr == "MS" and len(food) >= 178
    assert food["SP"].notna().all() and (food["SP"] > 0).all()
    assert food["BR"].iloc[0] == pytest.approx(food.drop(columns="BR").iloc[0].sum())
    assert temp.index[0] == pd.Timestamp("2012-01-01")
    assert temp.reindex(food.index).notna().all().all()
    assert "RR" not in ed.complete_states(food)  # has empty months


def test_billed_february_is_not_short(food):
    # billing cycles, not calendar months: February is above the yearly mean in MWh
    sp = np.log(food["SP"].loc[:"2025"])
    by_month = (sp - sp.groupby(sp.index.year).transform("mean")).groupby(sp.index.month).mean()
    assert by_month.loc[2] > 0


def test_anomaly_uses_only_the_past():
    idx = pd.date_range("2020-01-01", periods=36, freq="MS")
    t = pd.Series(np.r_[np.zeros(24), np.full(12, 5.0)], index=idx)
    anom = ed.temperature_anomaly(t, until=idx[23])
    assert (anom.iloc[:24] == 0).all() and (anom.iloc[24:] == 5).all()


def test_run_backtest_matches_tslib(food):
    y = food["SP"]
    mine = ed.run_backtest(y, {"snaive": ed.snaive}, initial=150, horizon=12, step=6)
    ref = backtest(y, {"snaive": ed.snaive}, initial=150, horizon=12, step=6)
    cols = ["origin", "date", "h", "model", "actual", "forecast"]
    pd.testing.assert_frame_equal(mine[cols], ref[cols])
    assert (mine["scale"] > 0).all()


def test_forecasters_return_the_horizon(food, temp):
    y = food["SP"].iloc[:120]
    t = temp["SP"].reindex(food.index)
    for name, fn in ed.forecasters(t, auto=False).items():
        pred = fn(y.to_numpy(), 12)
        assert pred.shape == (12,), name
        assert np.all(np.abs(np.log(pred / y.iloc[-12:].mean())) < 0.3), name


def test_temperature_forecasters_differ_only_through_the_future(food, temp):
    y = food["SP"].iloc[:120].to_numpy()
    t = temp["SP"].reindex(food.index)
    # future months set to their calendar mean: the "actual" anomaly is then zero
    clim = t.iloc[:120].groupby(t.index[:120].month).mean()
    flat = t.copy()
    flat.iloc[120:] = clim.reindex(t.index[120:].month).to_numpy()
    a = ed.airline_with(flat, "actual")(y, 12)
    b = ed.airline_with(t, "climatology")(y, 12)
    np.testing.assert_allclose(a, b, rtol=1e-6)


def test_summarize_win_rate_of_the_reference_is_zero(food):
    r = ed.run_backtest(food["SP"], {"snaive": ed.snaive, "airline": ed.airline},
                        initial=150, horizon=12, step=6)
    s = ed.summarize(r)
    assert s.loc["snaive", "win_vs_snaive"] == 0
    assert 0 <= s.loc["airline", "win_vs_snaive"] <= 1
    assert s.loc["airline", "mape"] > 0


def test_summarize_matches_the_reference_within_each_state(food):
    parts = []
    for uf in ["SC", "SP"]:
        r = ed.run_backtest(food[uf], {"snaive": ed.snaive, "holt_winters": ed.holt_winters},
                            initial=160, horizon=6, step=6)
        parts.append(r.assign(uf=uf))
    both = pd.concat(parts, ignore_index=True)
    s = ed.summarize(both)
    assert s.loc["snaive", "win_vs_snaive"] == 0
    per_state = ed.summarize(both, by=("uf", "model"))["win_vs_snaive"].xs("holt_winters", level="model")
    assert s.loc["holt_winters", "win_vs_snaive"] == pytest.approx(per_state.mean())


def test_forecast_interval_brackets_the_point(food):
    fc = ed.forecast(food["SP"], 14)
    assert fc.index[0] == food.index[-1] + pd.offsets.MonthBegin()
    assert (fc["lower"] < fc["forecast"]).all() and (fc["forecast"] < fc["upper"]).all()


@pytest.mark.spark
def test_spark_backtest_matches_pandas(spark, food, temp):
    states = ["SC", "SP"]
    sdf = ed.to_long(spark, food, temp, states)
    got = ed.state_backtest(sdf, initial=156, horizon=6, step=6, auto=False).toPandas()
    assert set(got["uf"]) == set(states)
    sp = got[got["uf"] == "SP"].sort_values(["origin", "model", "h"]).reset_index(drop=True)
    ref = ed.run_backtest(food["SP"], ed.forecasters(temp["SP"].reindex(food.index), auto=False),
                          initial=156, horizon=6, step=6)
    ref = ref.sort_values(["origin", "model", "h"]).reset_index(drop=True)
    np.testing.assert_allclose(sp["forecast"], ref["forecast"], rtol=1e-6)


@pytest.mark.spark
def test_job_runs(spark, tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parent / "jobs"))
    import state_backtest

    res = state_backtest.main(["--out", str(tmp_path), "--states", "SP", "--no-auto",
                               "--initial", "160", "--horizon", "6", "--step", "6"],
                              spark=spark)
    assert (tmp_path / "state_backtest.csv").exists()
    assert set(res["model"]) == {"snaive", "holt_winters", "airline", "airline_temp",
                                 "airline_temp_actual"}
