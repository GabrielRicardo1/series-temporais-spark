import importlib.util
import json
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import iot_anomaly as ia  # noqa: E402


def job(name):
    # jobs are loaded by path: other projects also have jobs/train.py and jobs/deploy.py
    spec = importlib.util.spec_from_file_location(f"iot_{name}", HERE / "jobs" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_course_data_shape():
    df = ia.load_course()
    assert len(df) == 100
    assert set(ia.FEATURES) <= set(df.columns)
    # the whole "history" was written in a few milliseconds
    assert df["timestamp"].max() - df["timestamp"].min() < pd.Timedelta("1s")


def test_scale_and_max_z_on_course_stream():
    X = ia.load_course()[ia.FEATURES].to_numpy()
    params = {"mean": X.mean(0).tolist(), "std": X.std(0, ddof=1).tolist()}
    Z = ia.scale(ia.stream_frame()[ia.FEATURES].to_numpy(), params)
    z = ia.max_abs_z(Z)
    flagged = ia.stream_frame()["anomaly"].to_numpy()
    assert (z[flagged] > 10).all()
    assert (z[~flagged] < 4).all()


def test_spike_readings_changes_one_column():
    Z = np.zeros((5, 3))
    out = ia.spike_readings(Z, 1, 4.0)
    assert (out[:, 1] == 4).all() and (out[:, [0, 2]] == 0).all()
    assert (Z == 0).all()


def test_sliding_windows_alignment():
    idx = pd.date_range("2024-01-01", periods=10, freq="5min")
    W = ia.sliding_windows(np.arange(10), 4)
    assert W.shape == (7, 4, 1)
    assert W[0, :, 0].tolist() == [0, 1, 2, 3]
    s = ia.window_scores(idx, np.arange(7), 4)
    assert s.index[0] == idx[3] and s.index[-1] == idx[-1]


def test_rolling_z_uses_only_the_past():
    rng = np.random.default_rng(0)
    s = pd.Series(rng.normal(size=200), index=pd.date_range("2024-01-01", periods=200, freq="5min"))
    a = ia.rolling_z(s, 24)
    s2 = s.copy()
    s2.iloc[150:] += 50
    b = ia.rolling_z(s2, 24)
    pd.testing.assert_series_equal(a.iloc[:150], b.iloc[:150])
    assert b.iloc[150] > 20


def test_alarm_events_and_evaluation():
    t = pd.to_datetime(["2024-01-01 00:00", "2024-01-01 00:05", "2024-01-01 03:00",
                        "2024-01-05 12:00"])
    ev = ia.alarm_events(t, gap="1h")
    assert ev["n"].tolist() == [2, 1, 1]
    windows = [(pd.Timestamp("2024-01-01 02:00"), pd.Timestamp("2024-01-01 06:00")),
               (pd.Timestamp("2024-01-03"), pd.Timestamp("2024-01-04"))]
    points = pd.to_datetime(["2024-01-01 04:00", "2024-01-03 12:00"])
    summary, per = ia.evaluate_events(ev, windows, points, days=7)
    assert summary["detected"] == 1 and summary["false_alarms"] == 2
    assert per.loc[0, "lead_h"] == pytest.approx(1.0)
    assert np.isnan(per.loc[1, "lead_h"])


def test_merge_events_joins_close_events():
    ev = pd.DataFrame({"start": pd.to_datetime(["2024-01-01 00:00", "2024-01-01 02:00", "2024-01-01 09:00"]),
                       "end": pd.to_datetime(["2024-01-01 01:00", "2024-01-01 03:00", "2024-01-01 09:00"]),
                       "n": [5, 3, 1]})
    assert len(ia.merge_events(ev, "30min")) == 3
    merged = ia.merge_events(ev, "1h")
    assert merged["n"].tolist() == [8, 1]
    assert merged["end"].iloc[0] == pd.Timestamp("2024-01-01 03:00")
    assert len(ia.merge_events(ev, "6h")) == 1


def test_machine_series_and_labels():
    s = ia.load_machine()
    points, windows = ia.machine_labels()
    assert s.index.is_monotonic_increasing and s.index.is_unique
    assert len(points) == len(windows) == 4
    assert all(a < p < b for (a, b), p in zip(windows, points))


@pytest.mark.spark
def test_spark_scaler_learns_mean_and_sample_std(spark):
    sdf = ia.spark_load(spark)
    _, params = ia.fit_scaler(sdf)
    X = ia.load_course()[ia.FEATURES].to_numpy()
    np.testing.assert_allclose(params["mean"], X.mean(0), rtol=1e-5)
    np.testing.assert_allclose(params["std"], X.std(0, ddof=1), rtol=1e-5)


@pytest.mark.spark
def test_parse_stream_lines(spark):
    deploy = job("deploy")

    lines = [json.dumps(r) for r in ia.COURSE_STREAM] + ["not json"]
    df = deploy.parse(spark.createDataFrame([(x,) for x in lines], ["value"])).toPandas()
    assert len(df) == 6
    assert df["timestamp"].iloc[0] == "2025-10-09T15:00:00Z"
    assert df["pressao"].iloc[4] == pytest.approx(1.5)


def test_autoencoder_reconstructs_normal_readings():
    pytest.importorskip("tensorflow")
    rng = np.random.default_rng(1)
    Z = rng.standard_normal((200, 3))
    model = ia.build_autoencoder(1, 3, units=32, seed=1)
    X = ia.as_steps(Z)
    before = ia.reconstruction_error(model, X).mean()
    model.fit(X, X, epochs=20, batch_size=8, verbose=0)
    err = ia.reconstruction_error(model, X)
    assert err.shape == (200,)
    assert err.mean() < before / 2
    far = ia.reconstruction_error(model, ia.as_steps(ia.spike_readings(Z[:20], 0, 30)))
    assert far.min() > err.max()


def _train(spark, out):
    train = job("train")

    return train.main(["--out", str(out), "--epochs", "8", "--batch-size", "8", "--units", "16"],
                      spark=spark)


@pytest.mark.spark
def test_train_job_saves_a_working_model(spark, tmp_path):
    pytest.importorskip("tensorflow")
    meta = _train(spark, tmp_path)
    assert meta["rows_train"] + meta["rows_test"] == 100
    model, params, saved = ia.load_artifacts(tmp_path)
    assert saved["threshold"] == ia.COURSE_THRESHOLD
    df = ia.score_readings(ia.COURSE_STREAM, model, params, threshold=5.0)
    flagged = np.array(ia.COURSE_STREAM_ANOMALY)
    assert df.loc[flagged, "error"].min() > df.loc[~flagged, "error"].max()
    assert df["anomaly"].tolist() == ia.COURSE_STREAM_ANOMALY


@pytest.mark.spark
@pytest.mark.writes
def test_deploy_scores_a_socket_stream(spark, tmp_path):
    pytest.importorskip("tensorflow")
    deploy, send = job("deploy"), job("send")

    _train(spark, tmp_path / "model")
    srv = send.listen("127.0.0.1", 0)
    port = srv.getsockname()[1]
    lines = [json.dumps(r) for r in ia.COURSE_STREAM]
    sender = threading.Thread(target=send.serve, args=(srv, lines, 0.3, 8.0), daemon=True)
    sender.start()
    out = tmp_path / "stream.csv"
    scored = deploy.main(["--model", str(tmp_path / "model"), "--host", "127.0.0.1",
                          "--port", str(port), "--threshold", "5", "--timeout", "30",
                          "--out", str(out)], spark=spark)
    assert len(scored) == 6
    assert scored["anomaly"].tolist() == ia.COURSE_STREAM_ANOMALY
    assert len(pd.read_csv(out)) == 6
