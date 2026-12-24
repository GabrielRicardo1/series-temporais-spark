import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import irregular_sales as irr

HERE = Path(__file__).resolve().parent


def load_job(name):
    # Loaded by path under a unique name: other projects also have jobs/train.py.
    spec = importlib.util.spec_from_file_location(f"irregular_{name}", HERE / "jobs" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def sales():
    return irr.load_sales()


@pytest.fixture(scope="module")
def monthly(sales):
    return irr.course_monthly(sales)


def test_file_is_two_blocks(sales):
    assert len(sales) == 32440
    houses = (sales["kind"] == "casa").to_numpy()
    n_houses = houses.sum()
    assert houses[:n_houses].all() and not houses[n_houses:].any()
    # sorted inside each block, so the only step back in time is where apartments start
    back = np.flatnonzero(np.diff(sales["date"].to_numpy()) < np.timedelta64(0, "D"))
    assert back.tolist() == [n_houses - 1]


def test_last_year_repeats_the_one_before(sales):
    rep = irr.copied_year(sales, start="2023-07-01")
    after = rep["month"].ge("2023-08") | (rep["month"].eq("2023-07") & rep["day"].ge(27))
    assert (len(rep[after]), rep.loc[after, "repeated"].sum()) == (2863, 2859)
    assert rep.loc[~after, "repeated"].sum() <= 2
    real = irr.drop_copy(sales)
    assert len(real) == 29577 and real["date"].max() == irr.REAL_END


def test_course_table_and_rounding(monthly):
    assert len(monthly) == 162 and monthly["sales"].min() >= 2
    assert monthly["bedrooms"].value_counts().to_dict() == {3.0: 156, 4.0: 6}
    assert monthly.loc["2011-02-28", "sales"] == 2


def test_course_numbers(monthly):
    train, test = irr.course_split(monthly)
    assert (len(train), len(test)) == (129, 33)
    model = irr.fit_course(train)
    mae = np.mean(np.abs(test["log_price"] - model.predict(test[irr.COURSE_FEATURES])))
    assert mae == pytest.approx(0.0577174785, abs=1e-9)
    assert irr.course_forecast(model, 4, 2024, 8) == pytest.approx(727728.53, abs=0.01)


def test_segments_cover_every_sale(sales):
    seg = irr.segment(sales)
    assert set(seg) == set(irr.SEGMENTS)
    assert (seg[sales["kind"] == "casa"].str.startswith("casa_")).all()


def test_hedonic_recovers_planted_index():
    rng = np.random.default_rng(0)
    months = pd.date_range("2020-01-31", periods=24, freq="ME")
    n = 6000
    df = pd.DataFrame({"date": rng.choice(months, n),
                       "kind": rng.choice(["casa", "apartamento"], n, p=[0.7, 0.3]),
                       "bedrooms": rng.integers(1, 6, n)})
    true_house = np.linspace(13.0, 13.3, 24)
    true_apt = np.full(24, 12.8)
    eff = irr.segment_effects_table(pd.Series({"apto_1": -0.2, "apto_3": 0.3, "casa_2": -0.2,
                                               "casa_4": 0.25, "casa_5": 0.45}))
    pos = pd.DatetimeIndex(df["date"]).month - 1 + 12 * (pd.DatetimeIndex(df["date"]).year - 2020)
    level = np.where(df["kind"] == "casa", true_house[pos], true_apt[pos])
    df["price"] = np.exp(level + eff.reindex(irr.segment(df)).to_numpy())
    index, effects, resid = irr.hedonic_index(df)
    assert np.allclose(index["casa"], true_house) and np.allclose(index["apto"], true_apt)
    assert np.allclose(effects, eff.drop(list(irr.REFERENCE.values())).reindex(effects.index))
    assert np.abs(resid).max() < 1e-9


def test_months_without_apartments_are_nan(sales):
    index, _, _ = irr.hedonic_index(sales)
    apts = sales[sales["kind"] == "apartamento"]
    counts = apts.groupby(irr.month_end(apts["date"])).size()
    assert index["apto"].isna().sum() == 162 - len(counts) == 7
    assert index["casa"].notna().all()


def test_backtest_only_uses_the_past(monthly):
    frame = monthly.copy()
    bt = irr.backtest_monthly(frame, "log_price", initial=48, horizon=12, step=6)
    assert (bt["date"] > bt["origin"]).all()
    frame.iloc[-12:, frame.columns.get_loc("log_price")] = 99.0
    bt2 = irr.backtest_monthly(frame, "log_price", initial=48, horizon=12, step=6)
    first = bt["origin"] == bt["origin"].min()
    assert np.allclose(bt.loc[first, "forecast"], bt2.loc[first, "forecast"])


def test_predict_sales_after_cutoff(sales):
    pred = irr.predict_sales(irr.drop_copy(sales), pd.Timestamp("2021-10-31"))
    assert len(pred) == 6160 and (pred["month"] > pd.Timestamp("2021-10-31")).all()
    assert pred.drop(columns=["date", "month", "segment"]).notna().all().all()
    err = irr.sale_errors(pred)
    assert err.loc["mediana do segmento", "erro mediano %"] < err.loc["curso, por imóvel", "erro mediano %"]


@pytest.mark.spark
def test_spark_course_matches_pandas(spark, monthly):
    sm = irr.spark_course_monthly(irr.to_spark(spark)).toPandas().set_index("date")
    sm.index = pd.to_datetime(sm.index)
    assert np.allclose(sm["log_price"], monthly["log_price"])
    assert (sm["bedrooms"].to_numpy() == monthly["bedrooms"].to_numpy()).all()
    assert (sm["sales"].to_numpy() == monthly["sales"].to_numpy()).all()


@pytest.mark.spark
def test_spark_hedonic_matches_numpy(spark, sales):
    index, effects, _ = irr.spark_hedonic_index(irr.to_spark(spark))
    ref_index, ref_effects, _ = irr.hedonic_index(sales)
    assert index.index.equals(ref_index.index)
    assert np.allclose(index.to_numpy(), ref_index.to_numpy(), atol=1e-7, equal_nan=True)
    assert np.allclose(effects.reindex(ref_effects.index), ref_effects, atol=1e-7)


@pytest.mark.spark
def test_job_runs(spark, tmp_path):
    train = load_job("train")
    course, index, _ = train.main(["--out", str(tmp_path)], spark=spark)
    assert course.loc[0, "test_mae_log"] == pytest.approx(0.0577174785, abs=1e-8)
    assert course.loc[0, "forecast_price"] == pytest.approx(727728.53, abs=0.05)
    assert len(index) == 150 and index.index[-1] == pd.Timestamp("2023-07-31")
    assert {p.name for p in tmp_path.iterdir()} == {"spark_course.csv", "spark_index.csv",
                                                    "spark_effects.csv"}


@pytest.mark.spark
@pytest.mark.writes
def test_job_saves_the_pipeline(spark, tmp_path):
    from pyspark.ml import PipelineModel

    train = load_job("train")

    train.main(["--out", str(tmp_path / "out"), "--model-dir", str(tmp_path / "model")], spark=spark)
    assert len(PipelineModel.load(str(tmp_path / "model")).stages) == 3
