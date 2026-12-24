import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import sales
from tslib import baselines
from tslib.validation import backtest


def load_job(name):
    """Load jobs/<name>.py under a unique module name; other projects have jobs called train too."""
    path = Path(__file__).resolve().parent / "jobs" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"sales_job_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def course():
    return sales.load_course()


def test_course_data_is_airpassengers_from_april_1949(course):
    assert len(course) == 144 and course.index[0] == pd.Timestamp("2013-01-01")
    airpassengers_1949_apr_dec = [129, 121, 135, 148, 148, 136, 119, 104, 118]
    airpassengers_1960 = [417, 391, 419, 461, 472, 535, 622, 606, 508, 461, 390, 432]
    assert course.iloc[3:12].tolist() == airpassengers_1949_apr_dec
    assert course.iloc[-12:].tolist() == airpassengers_1960


def test_retail_snapshot_is_monthly_and_complete():
    s = sales.load_retail()
    assert s.index[0] == pd.Timestamp("2000-01-01")
    assert (s.index == pd.date_range(s.index[0], s.index[-1], freq="MS")).all()
    assert s.loc["2022"].mean() == pytest.approx(100, abs=0.01)  # index base 2022=100


def test_parse_sidra():
    payload = [{"V": "Valor", "D3C": "Mês (Código)"},
               {"V": "101.5", "D3C": "202402"}, {"V": "99.0", "D3C": "202401"}]
    s = sales.parse_sidra(payload)
    assert s.index[0] == pd.Timestamp("2024-01-01") and s.tolist() == [99.0, 101.5]


def test_calendar_counts_months_from_the_epoch():
    cal = sales.calendar_frame(pd.to_datetime(["2000-01-01", "2013-01-01", "2024-12-01"]))
    assert cal["t"].tolist() == [0, 156, 299]
    assert cal["month0"].tolist() == [0, 0, 11]


def test_next_months():
    assert sales.next_months("2024-12-01", 3) == ["2025-01", "2025-02", "2025-03"]


def test_seasonal_regression_recovers_a_log_linear_seasonal_series():
    idx = pd.date_range("2010-01-01", periods=72, freq="MS")
    profile = np.r_[np.linspace(-0.2, 0.3, 11), 0.0]
    log_y = 4 + 0.01 * np.arange(72) + profile[idx.month - 1]
    y = np.exp(log_y)
    pred = sales.seasonal_regression(idx[0], window=36)(y[:60], 12)
    np.testing.assert_allclose(pred, y[60:], rtol=1e-9)


def test_seasonal_regression_window_ignores_old_level():
    idx = pd.date_range("2010-01-01", periods=60, freq="MS")
    y = np.r_[np.full(36, 1000.0), np.full(24, 10.0)]
    pred = sales.seasonal_regression(idx[0], window=24)(y, 6)
    np.testing.assert_allclose(pred, 10.0, rtol=1e-9)


def test_course_regression_forecast_rises_through_the_year(course):
    pred = sales.course_regression(course.index[0])(course.to_numpy(), 12)
    assert (np.diff(pred) > 0).all()  # December above July, which the data never shows


def test_interval_from_backtest():
    results = pd.DataFrame({"model": ["m"] * 4, "h": [1, 1, 2, 2],
                            "actual": [110.0, 90.0, 120.0, 80.0], "forecast": [100.0] * 4})
    q = sales.interval_from_backtest(results, "m", levels=(0.0, 1.0))
    assert q.loc[1, "hi"] == pytest.approx(np.log(1.1))
    assert q.loc[2, "lo"] == pytest.approx(np.log(0.8))


@pytest.mark.spark
def test_spark_calendar_matches_pandas(spark, course):
    sdf = sales.to_spark(spark, course.iloc[:30]).toPandas()
    cal = sales.calendar_frame(course.index[:30])
    for col in ["year", "month", "month0", "t"]:
        assert sdf[col].tolist() == cal[col].tolist()


@pytest.mark.spark
def test_spark_pipelines_match_their_numpy_twins(spark, course):
    sdf = sales.to_spark(spark, course)
    future = sales.months_frame(spark, sales.DEPLOY_MONTHS)

    seasonal = sales.fit_seasonal(sdf, window=84)
    got = seasonal.transform(future).orderBy("date").toPandas()["forecast"].to_numpy()
    expected = sales.seasonal_regression(course.index[0], 84)(course.to_numpy(), 6)
    np.testing.assert_allclose(got, expected, rtol=1e-6)

    course_model = sales.course_pipeline().fit(sdf)
    got = course_model.transform(future).orderBy("date").toPandas()["forecast"].to_numpy()
    expected = sales.course_regression(course.index[0])(course.to_numpy(), 6)
    np.testing.assert_allclose(got, expected, rtol=1e-6)


@pytest.mark.spark
def test_spark_backtest_matches_tslib(spark, course):
    y = course.iloc[:60]
    forecasters = {"sazonal ingênua": lambda h, H: baselines.seasonal_naive(h, H, 12),
                   "regressão": sales.seasonal_regression(y.index[0], 36)}
    got = sales.spark_backtest(spark, y, forecasters, initial=48, horizon=3, step=2,
                               partitions=2)
    expected = backtest(y, forecasters, initial=48, horizon=3, step=2)
    pd.testing.assert_frame_equal(got, expected, check_dtype=False)


@pytest.mark.spark
@pytest.mark.writes
def test_train_and_deploy_jobs(spark, tmp_path):
    train, deploy = load_job("train"), load_job("deploy")

    model = tmp_path / "model"
    out = tmp_path / "forecast.csv"
    train.main(["--model", str(model), "--holdout", "12"], spark=spark)
    deploy.main(["--model", str(model), "--months", "6", "--out", str(out)], spark=spark)
    pred = pd.read_csv(out)
    assert pred["date"].tolist() == sales.DEPLOY_MONTHS
    course = sales.load_course()
    expected = sales.seasonal_regression(course.index[0], 84)(course.to_numpy(), 6)
    np.testing.assert_allclose(pred["forecast"], expected, atol=0.06)
