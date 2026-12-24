import contextlib
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stock_stats as ss  # noqa: E402


@pytest.fixture(scope="module")
def prices():
    return ss.load_prices("adj_close")


def synthetic_pair(n=1500, beta=0.3, seed=0):
    """x leads y by one day; y does not lead x."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = np.r_[0.0, beta * x[:-1]] + rng.normal(size=n)
    idx = pd.bdate_range("2015-01-01", periods=n)
    return pd.DataFrame({"x": x, "y": y}, index=idx)


def garch_returns(n=2500, seed=1):
    rng = np.random.default_rng(seed)
    omega, alpha, beta = 1e-6, 0.1, 0.85
    r = np.zeros(n)
    var = omega / (1 - alpha - beta)
    for t in range(n):
        r[t] = np.sqrt(var) * rng.standard_normal()
        var = omega + alpha * r[t] ** 2 + beta * var
    return r


def to_prices(r):
    idx = pd.bdate_range("2013-07-01", periods=len(r) + 1)
    return pd.Series(100 * np.exp(np.r_[0.0, np.cumsum(r)]), index=idx)


def test_snapshot_shape(prices):
    assert list(prices.columns) == ss.DOW30 + [ss.MARKET]
    assert prices.index.min() == pd.Timestamp("2013-07-01")
    assert prices.index.max() == pd.Timestamp("2023-06-29")
    assert prices.index.is_unique and prices.index.is_monotonic_increasing
    assert not prices.isna().any().any()
    close = ss.load_prices("close")
    assert list(close.columns) == ["MSFT", "AAPL"]
    assert close.index.equals(prices.index)


def test_log_returns(prices):
    r = ss.log_returns(prices[["MSFT"]])
    assert len(r) == len(prices) - 1
    expected = np.log(prices["MSFT"].iloc[1] / prices["MSFT"].iloc[0])
    assert r["MSFT"].iloc[0] == pytest.approx(expected)


def test_granger_matches_statsmodels(prices):
    from statsmodels.tsa.stattools import grangercausalitytests

    r = ss.log_returns(prices[["AAPL", "MSFT"]])
    with contextlib.redirect_stdout(io.StringIO()):
        ref = grangercausalitytests(r[["AAPL", "MSFT"]], maxlag=2)
    for lag in (1, 2):
        f, p = ss.granger_test(r, "AAPL", "MSFT", lag)
        assert f == pytest.approx(ref[lag][0]["ssr_ftest"][0], rel=1e-9)
        assert p == pytest.approx(ref[lag][0]["ssr_ftest"][1], rel=1e-9)


def test_granger_finds_planted_direction():
    df = synthetic_pair()
    assert ss.granger_test(df, "y", "x", 1, cov_type="HC3")[1] < 1e-6
    assert ss.granger_test(df, "x", "y", 1, cov_type="HC3")[1] > 0.01


def test_granger_control_absorbs_common_driver():
    # z drives both with a lag; x only looks like it leads y because it tracks z
    rng = np.random.default_rng(3)
    n = 2000
    z = rng.normal(size=n)
    x = z + 0.3 * rng.normal(size=n)
    y = np.r_[0.0, 0.4 * z[:-1]] + rng.normal(size=n)
    df = pd.DataFrame({"x": x, "y": y, "z": z})
    assert ss.granger_test(df, "y", "x", 1)[1] < 1e-6
    assert ss.granger_test(df, "y", "x", 1, controls=("z",))[1] > 0.01


def test_course_tests_on_random_walk():
    rng = np.random.default_rng(4)
    walk = 100 + np.cumsum(rng.normal(size=1000))
    out = ss.course_tests(walk)
    assert list(out.index) == ["Shapiro-Wilk", "Anderson-Darling", "Levene, 1st half x 2nd half",
                               "ADF", "KPSS", "Phillips-Perron", "Ljung-Box, lag 40"]
    assert out.loc["ADF", "p_value"] > 0.05
    assert out.loc["Ljung-Box, lag 40", "p_value"] < 1e-10


def test_return_tests_iid_normal():
    rng = np.random.default_rng(5)
    out = ss.return_tests(to_prices(rng.normal(0, 0.01, size=2000)))
    assert out["n"] == 2000
    assert out["jarque_bera_p"] > 0.01
    assert out["arch_lm5_p"] > 0.01
    assert out["adf_ret_p"] < 0.01
    assert out["ann_vol"] == pytest.approx(0.01 * np.sqrt(252), rel=0.05)


def test_return_tests_flags_volatility_clustering():
    out = ss.return_tests(to_prices(garch_returns()))
    assert out["arch_lm5_p"] < 1e-6
    assert out["ljung_box5_sq_p"] < 1e-6
    assert out["excess_kurtosis"] > 0.5


def test_anderson_normal_bounds():
    rng = np.random.default_rng(6)
    stat, p = ss.anderson_normal(rng.standard_t(3, size=2000))
    assert stat > 1.0 and p == pytest.approx(0.01)
    stat, p = ss.anderson_normal(rng.normal(size=300))
    assert stat < 0.75 and p > 0.05


def test_bh_reject():
    reject, adjusted = ss.bh_reject([0.001, 0.01, 0.03, 0.04, 0.5])
    assert reject.tolist() == [True, True, True, True, False]
    assert adjusted[0] == pytest.approx(0.005)
    reject, _ = ss.bh_reject([0.04] + [0.9] * 19)
    assert not reject.any()


def test_forecaster_uses_only_the_past():
    df = synthetic_pair(n=300)
    f = ss.lag_regression_forecaster(df, "y", ["y", "x"])
    history = df["y"].to_numpy()[:200]
    first = f(history, 1)[0]
    bumped = df.copy()
    bumped.iloc[200:, :] += 50.0  # the future
    assert ss.lag_regression_forecaster(bumped, "y", ["y", "x"])(history, 1)[0] == pytest.approx(first)
    # and it does use x at t-1: moving x[199] moves the forecast for day 200
    moved = df.copy()
    moved.iloc[199, moved.columns.get_loc("x")] += 10.0
    assert ss.lag_regression_forecaster(moved, "y", ["y", "x"])(history, 1)[0] != pytest.approx(first)


def test_diebold_mariano_sign():
    rng = np.random.default_rng(7)
    actual = rng.normal(size=500)
    good = actual + rng.normal(0, 0.1, size=500)
    bad = actual + rng.normal(0, 1.0, size=500)
    stat, p = ss.diebold_mariano(actual, good, bad)
    assert stat < 0 and p < 1e-6


@pytest.mark.spark
def test_spark_returns_and_summary(spark, prices):
    sub = prices[["MSFT", "AAPL"]]
    sdf = ss.spark_returns(ss.to_long(spark, sub))
    got = sdf.toPandas().pivot(index="date", columns="ticker", values="ret")
    expected = ss.log_returns(sub)
    assert np.allclose(got[["MSFT", "AAPL"]].to_numpy(), expected.to_numpy())
    summary = ss.spark_summary(sdf).toPandas().set_index("ticker")
    assert summary.loc["MSFT", "ann_vol"] == pytest.approx(
        expected["MSFT"].std() * np.sqrt(252), rel=1e-9)


@pytest.mark.spark
def test_spark_battery_matches_pandas(spark, prices):
    sub = prices[["KO", "NVDA"]]
    got = ss.spark_battery(ss.to_long(spark, sub)).toPandas().set_index("ticker")
    for t in sub.columns:
        ref = ss.return_tests(sub[t])
        for key, value in ref.items():
            assert got.loc[t, key] == pytest.approx(value, rel=1e-6, abs=1e-12), (t, key)


@pytest.mark.spark
def test_spark_pairwise_granger(spark, prices):
    r = ss.log_returns(prices[["MSFT", "AAPL", "KO", "SPY"]])
    got = ss.spark_pairwise_granger(spark, r, partitions=2).toPandas()
    assert len(got) == 6
    row = got[(got.y == "AAPL") & (got.x == "MSFT")].iloc[0]
    assert row.p == pytest.approx(ss.granger_test(r, "AAPL", "MSFT", 1, cov_type="HC3")[1])
    assert row.p_market == pytest.approx(
        ss.granger_test(r, "AAPL", "MSFT", 1, controls=("SPY",), cov_type="HC3")[1])


@pytest.mark.spark
def test_job_runs(spark, tmp_path):
    sys.path.insert(0, str(Path(__file__).resolve().parent / "jobs"))
    import dow_tests

    battery, granger = dow_tests.main(["--out", str(tmp_path), "--tickers", "MSFT", "AAPL", "KO"],
                                      spark=spark)
    assert (tmp_path / "battery.csv").exists() and (tmp_path / "granger_pairs.csv").exists()
    assert len(battery) == 4 and len(granger) == 6
