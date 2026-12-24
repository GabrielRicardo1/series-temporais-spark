"""Project 8: anomaly detection on IoT sensor readings.

Two datasets:
- the course file (data/sensors_course.csv): temperature, humidity and pressure
  from nine sensors, scored one reading at a time;
- the machine temperature series from the Numenta Anomaly Benchmark
  (data/machine_temperature.csv), one reading every 5 minutes with four labeled
  failure windows, used to see what a detector does over time.

TensorFlow and PySpark are imported inside the functions that need them, so the
numpy parts work without either.
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUTPUT = HERE / "output"

FEATURES = ["temperatura", "umidade", "pressao"]
COURSE_THRESHOLD = 0.8  # mean absolute reconstruction error, set by hand in the course

# The six readings typed into the socket in the course (LEIAME.txt); 3, 4 and 5 are the anomalies
COURSE_STREAM = [
    {"sensor_id": "sensor_1", "timestamp": "2025-10-09T15:00:00Z", "temperatura": 22.5, "umidade": 45.0, "pressao": 1013.0},
    {"sensor_id": "sensor_2", "timestamp": "2025-10-09T15:01:00Z", "temperatura": 23.0, "umidade": 50.0, "pressao": 1012.5},
    {"sensor_id": "sensor_3", "timestamp": "2025-10-09T15:02:00Z", "temperatura": 180.5, "umidade": 98.0, "pressao": 1013.2},
    {"sensor_id": "sensor_3", "timestamp": "2025-10-09T16:02:00Z", "temperatura": 24.0, "umidade": 150.0, "pressao": 1013.2},
    {"sensor_id": "sensor_2", "timestamp": "2025-10-09T17:01:00Z", "temperatura": 23.0, "umidade": 50.0, "pressao": 1.5},
    {"sensor_id": "sensor_2", "timestamp": "2025-10-09T18:01:00Z", "temperatura": 23.0, "umidade": 50.0, "pressao": 1014.5},
]
COURSE_STREAM_ANOMALY = [False, False, True, True, True, False]


# ---------------------------------------------------------------- course data

def load_course(path=None):
    df = pd.read_csv(path or DATA / "sensors_course.csv", parse_dates=["timestamp"])
    return df


def stream_frame():
    df = pd.DataFrame(COURSE_STREAM)
    df["anomaly"] = COURSE_STREAM_ANOMALY
    return df


def spark_schema():
    from pyspark.sql.types import FloatType, StringType, StructField, StructType, TimestampType

    return StructType([
        StructField("sensor_id", StringType(), True),
        StructField("timestamp", TimestampType(), True),
        *[StructField(c, FloatType(), True) for c in FEATURES],
    ])


def spark_load(spark, path=None):
    return spark.read.csv(str(path or DATA / "sensors_course.csv"), schema=spark_schema(), header=True)


def fit_scaler(sdf):
    """VectorAssembler + StandardScaler in Spark; returns the fitted model and the
    parameters it learned (one mean and one standard deviation per column)."""
    from pyspark.ml.feature import StandardScaler, VectorAssembler

    assembled = VectorAssembler(inputCols=FEATURES, outputCol="features").transform(sdf)
    model = StandardScaler(inputCol="features", outputCol="scaled",
                           withMean=True, withStd=True).fit(assembled)
    params = {"mean": model.mean.toArray().tolist(), "std": model.std.toArray().tolist()}
    return model, params


def scale(X, params):
    X = np.asarray(X, dtype=float)
    return (X - np.asarray(params["mean"])) / np.asarray(params["std"])


# ------------------------------------------------------------ autoencoder

def build_autoencoder(timesteps, n_features, units=64, seed=None):
    """The course network: LSTM encoder, RepeatVector, LSTM decoder, Dense per step."""
    import keras
    from keras import layers

    if seed is not None:
        keras.utils.set_random_seed(seed)
    model = keras.Sequential([
        layers.Input(shape=(timesteps, n_features)),
        layers.LSTM(units, activation="relu"),
        layers.RepeatVector(timesteps),
        layers.LSTM(units, activation="relu", return_sequences=True),
        layers.TimeDistributed(layers.Dense(n_features)),
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    return model


def reconstruction_error(model, X, batch_size=1024):
    """Mean absolute reconstruction error per sample (the course score)."""
    X = np.asarray(X, dtype="float32")
    pred = model.predict(X, batch_size=batch_size, verbose=0)
    return np.mean(np.abs(pred - X), axis=tuple(range(1, X.ndim)))


def as_steps(Z):
    """(n, features) -> (n, 1, features): one reading per sequence, as in the course."""
    Z = np.asarray(Z, dtype="float32")
    return Z.reshape(len(Z), 1, Z.shape[-1])


# ------------------------------------------------------------ other scores

def max_abs_z(Z):
    """Largest |z| across the columns of an already standardized matrix."""
    return np.abs(np.asarray(Z, dtype=float)).max(axis=1)


def spike_readings(Z, column, k):
    """Copies of standardized readings with `k` standard deviations added to one column."""
    out = np.array(Z, dtype=float, copy=True)
    out[:, column] += k
    return out


def threshold_from_scores(scores, q=1.0, margin=1.0):
    """Threshold from scores on normal data only: quantile q times a margin."""
    return float(np.quantile(np.asarray(scores, dtype=float), q) * margin)


# ------------------------------------------------- machine temperature (NAB)

def load_machine(path=None):
    s = pd.read_csv(path or DATA / "machine_temperature.csv", parse_dates=["timestamp"])
    s = s.drop_duplicates("timestamp").sort_values("timestamp").set_index("timestamp")["value"]
    return s


def machine_labels(path=None):
    lab = json.loads(Path(path or DATA / "machine_temperature_labels.json").read_text())
    points = pd.to_datetime(lab["points"])
    windows = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in lab["windows"]]
    return points, windows


def sliding_windows(values, width):
    """(n,) -> (n - width + 1, width, 1). Window i ends at position i + width - 1."""
    v = np.asarray(values, dtype="float32")
    w = np.lib.stride_tricks.sliding_window_view(v, width)
    return w[..., None].copy()


def window_scores(index, scores, width):
    """Put each window score on the timestamp of its last reading (no look-ahead)."""
    return pd.Series(np.asarray(scores, dtype=float), index=index[width - 1:])


def rolling_z(series, window, min_periods=None):
    """Distance of each reading from the median of the previous `window` readings,
    in units of their MAD (scaled to a standard deviation). Uses only the past."""
    past = series.shift(1)
    med = past.rolling(window, min_periods=min_periods or window).median()
    mad = (past - med).abs().rolling(window, min_periods=min_periods or window).median() * 1.4826
    return (series - med) / mad.replace(0, np.nan)


def alarm_events(alarms, gap="1h"):
    """Group alarm timestamps into events: a new event starts after `gap` without alarms."""
    t = pd.DatetimeIndex(alarms).sort_values()
    if len(t) == 0:
        return pd.DataFrame(columns=["start", "end", "n"])
    new = np.r_[True, np.diff(t.values) > pd.Timedelta(gap).to_timedelta64()]
    ev = pd.DataFrame({"t": t, "event": np.cumsum(new)})
    out = ev.groupby("event")["t"].agg(start="min", end="max", n="size").reset_index(drop=True)
    return out


def merge_events(events, gap):
    """Join events whose gap (end of one to start of the next) is at most `gap`."""
    if len(events) == 0:
        return events[["start", "end", "n"]].copy()
    ev = events.sort_values("start")
    new = (ev["start"] - ev["end"].cummax().shift()) > pd.Timedelta(gap)
    group = new.cumsum()
    return (ev.groupby(group).agg(start=("start", "min"), end=("end", "max"), n=("n", "sum"))
            .reset_index(drop=True))


def evaluate_events(events, windows, points, days):
    """Window-level hits and false alarms, in the spirit of the NAB scoring.

    A labeled window is detected when an event overlaps it. Events that touch no
    window are false alarms. `lead_h` is how many hours before the labeled point
    the first alarm in the window came (negative = after it).
    """
    rows = []
    hit_event = np.zeros(len(events), dtype=bool)
    for (a, b), p in zip(windows, points):
        overlap = (events["start"] <= b) & (events["end"] >= a) if len(events) else np.array([], bool)
        if len(events):
            hit_event |= np.asarray(overlap)
        first = events.loc[overlap, "start"].min() if np.any(overlap) else pd.NaT
        first = max(first, a) if pd.notna(first) else pd.NaT
        rows.append({"window_start": a, "label": p, "detected": bool(np.any(overlap)),
                     "first_alarm": first,
                     "lead_h": (p - first) / pd.Timedelta("1h") if pd.notna(first) else np.nan})
    per_window = pd.DataFrame(rows)
    false_alarms = int((~hit_event).sum())
    summary = {"detected": int(per_window["detected"].sum()), "windows": len(windows),
               "false_alarms": false_alarms, "false_alarms_per_week": false_alarms / days * 7}
    return summary, per_window


# ------------------------------------------------------------------ deploy

def save_artifacts(out, model, params, meta):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    model.save(out / "autoencoder.keras")
    (out / "scaler_params.json").write_text(json.dumps(params, indent=2))
    (out / "training.json").write_text(json.dumps(meta, indent=2))


def load_artifacts(path):
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    import keras

    path = Path(path)
    model = keras.models.load_model(path / "autoencoder.keras")
    params = json.loads((path / "scaler_params.json").read_text())
    meta = json.loads((path / "training.json").read_text())
    return model, params, meta


def score_readings(rows, model, params, threshold):
    """Score a list of readings (dicts with the FEATURES keys). Returns a DataFrame
    with the reconstruction error, the largest |z| and the anomaly flag."""
    df = pd.DataFrame(rows)
    if df.empty:
        return df.assign(error=[], max_z=[], anomaly=[])
    Z = scale(df[FEATURES].to_numpy(dtype=float), params)
    df["error"] = reconstruction_error(model, as_steps(Z))
    df["max_z"] = max_abs_z(Z)
    df["anomaly"] = df["error"] > threshold
    return df


# ------------------------------------------------------------------ charts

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
