import numpy as np
import pandas as pd
import pytest

import active_users as au


@pytest.fixture(scope="module")
def hourly():
    return au.load_hourly()


def test_monthly_is_airpassengers_after_the_ninth_month():
    s = au.load_monthly()
    assert len(s) == 144 and s.index[0] == pd.Timestamp("2013-01-01")
    airpassengers_1950 = [115, 126, 141, 135, 125, 149, 170, 170, 158, 133, 114, 140]
    assert s.iloc[12:24].tolist() == airpassengers_1950


def test_hourly_is_complete_and_matches_the_course_split(hourly):
    assert len(hourly) == 18288
    assert (hourly.index.to_series().diff().dropna() == pd.Timedelta(hours=1)).all()
    train, valid = au.course_split(hourly)
    assert len(train) == 16057 and len(valid) == 2230
    assert valid.index[0] - train.index[-1] == pd.Timedelta(hours=2)


def test_new_hours_follow_by_id_but_skip_a_leap_day(hourly):
    new = au.load_new_hours()
    assert len(new) == 5112 and new["id"].iloc[0] == len(hourly)
    assert (new["id"].diff().dropna() == 1).all()
    gaps = new["date"].diff().dropna()
    assert (gaps != pd.Timedelta(hours=1)).sum() == 1
    assert pd.Timestamp("2024-02-29 12:00") not in set(new["date"])


def test_original_calendar_moves_back_nine_years(hourly):
    idx = au.original_calendar(hourly.index[:1])
    assert idx[0] == pd.Timestamp("2012-08-25 00:00")


def test_stationarity_on_white_noise_and_random_walk():
    rng = np.random.default_rng(0)
    noise = rng.normal(size=500)
    walk = noise.cumsum()
    table = au.stationarity_table({"noise": noise, "walk": walk})
    assert table.loc["noise", "adf_p"] < 0.01
    assert table.loc["walk", "adf_p"] > 0.05
    assert table.loc["walk", "kpss_p"] < 0.05


def test_hour_of_week_recovers_trend_and_profile():
    period, weeks = 24, 6
    n = period * weeks
    profile = np.sin(np.arange(period) / period * 2 * np.pi)
    t = np.arange(n + period)
    log_y = 3 + 0.01 * t + np.resize(profile, n + period)
    y = np.exp(log_y)
    model = au.fit_hour_of_week(y[:n], weeks=weeks, period=period)
    pred = au.predict_hour_of_week(model, period)
    np.testing.assert_allclose(pred, y[n:], rtol=1e-8)


def test_hour_of_week_uses_only_the_last_weeks():
    y = np.r_[np.full(168 * 4, 1000.0), np.full(168 * 2, 10.0)]
    pred = au.hour_of_week(y, 24, weeks=2)
    np.testing.assert_allclose(pred, 10.0)


def test_hour_of_week_keeps_the_phase_when_the_window_starts_mid_week():
    period = 24
    pattern = np.exp(np.arange(period) / 10)
    y = np.resize(pattern, period * 5 + 7)
    pred = au.predict_hour_of_week(au.fit_hour_of_week(y, weeks=3, period=period), period)
    expected = np.resize(np.roll(pattern, -7), period)
    np.testing.assert_allclose(pred, expected, rtol=1e-8)


def test_interval_from_backtest():
    results = pd.DataFrame({"model": ["m"] * 4, "h": [1, 1, 2, 2],
                            "actual": [110.0, 90.0, 120.0, 80.0], "forecast": [100.0] * 4})
    q = au.interval_from_backtest(results, "m", levels=(0.0, 1.0), bucket=1)
    assert q.loc[1, "hi"] == pytest.approx(np.log(1.1))
    assert q.loc[2, "lo"] == pytest.approx(np.log(0.8))
    pooled = au.interval_from_backtest(results, "m", levels=(0.0, 1.0), bucket=2)
    assert list(pooled.index) == [1, 2]
    assert pooled.loc[1, "lo"] == pooled.loc[2, "lo"] == pytest.approx(np.log(0.8))


def test_forecast_new_hours_checks_continuity(hourly):
    new = au.load_new_hours().iloc[:48]
    out = au.forecast_new_hours(hourly, new, weeks=4)
    assert len(out) == 48 and (out["forecast"] > 0).all()
    with pytest.raises(ValueError):
        au.forecast_new_hours(hourly.iloc[:-1], new, weeks=4)


def test_parse_hourly_pageviews_fills_gaps_and_converts_timezone():
    payload = {"items": [{"timestamp": "2024010100", "views": 10},
                         {"timestamp": "2024010102", "views": 30}]}
    s = au.parse_hourly_pageviews(payload)
    assert len(s) == 3 and np.isnan(s.iloc[1])
    assert s.index[0].hour == 21


def test_predict_cli_writes_the_first_hours(tmp_path):
    import predict

    out = tmp_path / "f.csv"
    predict.main(["--out", str(out), "--hours", "24", "--backtest", str(tmp_path / "none.csv")])
    df = pd.read_csv(out)
    assert len(df) == 24 and list(df.columns) == ["id", "date", "forecast"]
