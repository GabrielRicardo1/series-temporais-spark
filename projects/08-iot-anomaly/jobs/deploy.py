"""Read sensor readings from a socket with Structured Streaming and flag anomalies.

    python jobs/deploy.py                                      # local[*], socket localhost:9999
    python jobs/deploy.py --master spark://127.0.0.1:7077        # native cluster (cluster/windows)
    docker exec spark-master spark-submit projects/08-iot-anomaly/jobs/deploy.py \
        --model /opt/spark/output/08-iot-anomaly/model --out /opt/spark/output/08-iot-anomaly/stream.csv
    docker exec spark-master python projects/08-iot-anomaly/jobs/send.py     # in another terminal

In Docker, TensorFlow has to be installed first (see jobs/train.py).
Something has to be listening on the port and sending one JSON reading per line,
e.g. `nc -lk 9999` or `python jobs/send.py`. Each micro-batch is collected once to
the driver, standardized with the saved scaler parameters and scored by the
autoencoder; the rows are printed and appended to --out.

Streaming keeps a checkpoint on disk, so on Windows it needs winutils.exe. The
test for this job runs in CI on Linux.
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import iot_anomaly as ia  # noqa: E402


def session(app, master=None):
    from pyspark.sql import SparkSession

    builder = (SparkSession.builder.appName(app)
               .config("spark.sql.session.timeZone", "UTC")
               .config("spark.ui.showConsoleProgress", "false"))
    # spark-submit sets the master itself; plain `python jobs/x.py` falls back to local
    if master or "PYSPARK_GATEWAY_PORT" not in os.environ:
        builder = builder.master(master or "local[*]")
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


COLUMNS = ["batch", "sensor_id", "timestamp", *ia.FEATURES, "error", "max_z", "anomaly"]


def parse(lines):
    """DataFrame with a string column `value` (one JSON per line) -> typed readings."""
    from pyspark.sql import functions as F

    return (lines.select(F.from_json(F.col("value").cast("string"), ia.spark_schema()).alias("r"))
            .select("r.*")
            .select("sensor_id", F.date_format("timestamp", "yyyy-MM-dd'T'HH:mm:ssX").alias("timestamp"),
                    *[F.col(c).cast("double").alias(c) for c in ia.FEATURES])
            .where(" and ".join(f"{c} is not null" for c in ia.FEATURES)))


def main(argv=None, spark=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=ia.OUTPUT / "model")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=9999)
    parser.add_argument("--threshold", type=float, default=None,
                        help="default: the one saved by train.py")
    parser.add_argument("--out", default=None, help="CSV to append the scored readings to")
    parser.add_argument("--timeout", type=float, default=None, help="seconds; default runs until stopped")
    parser.add_argument("--master", default=None)
    args = parser.parse_args(argv)

    model, params, meta = ia.load_artifacts(args.model)
    threshold = args.threshold if args.threshold is not None else meta["threshold"]
    out = Path(args.out) if args.out else None
    scored = []

    def score_batch(batch_df, batch_id):
        rows = [r.asDict() for r in batch_df.collect()]
        if not rows:
            return
        df = ia.score_readings(rows, model, params, threshold)
        df.insert(0, "batch", batch_id)
        df = df[COLUMNS]
        scored.append(df)
        for r in df.itertuples():
            flag = "ANOMALY" if r.anomaly else "ok"
            print(f"batch {batch_id} {r.sensor_id} {r.timestamp} error {r.error:.3f} "
                  f"max|z| {r.max_z:.1f} {flag}", flush=True)
        if out:
            out.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(out, mode="a", header=not out.exists(), index=False, float_format="%.4f")

    own = spark is None
    spark = spark or session("iot-anomaly-deploy", args.master)
    try:
        lines = (spark.readStream.format("socket")
                 .option("host", args.host).option("port", args.port).load())
        query = parse(lines).writeStream.foreachBatch(score_batch).start()
        print(f"listening on {args.host}:{args.port}, threshold {threshold}", flush=True)
        query.awaitTermination(args.timeout)
        query.stop()
    finally:
        if own:
            spark.stop()

    import pandas as pd

    return pd.concat(scored, ignore_index=True) if scored else pd.DataFrame(columns=COLUMNS)


if __name__ == "__main__":
    main()
