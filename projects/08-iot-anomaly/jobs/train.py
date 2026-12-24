"""Train the course autoencoder on the sensor history and save it with the scaler parameters.

    python jobs/train.py                                       # local[*]
    python jobs/train.py --master spark://127.0.0.1:7077         # native cluster (cluster/windows)
    docker exec spark-master pip install tensorflow-cpu         # once, the image has no TensorFlow
    docker exec spark-master spark-submit projects/08-iot-anomaly/jobs/train.py \
        --out /opt/spark/output/08-iot-anomaly/model

Spark reads the CSV, splits it and fits VectorAssembler + StandardScaler; the
network is trained with Keras on the driver, as in the course. Everything is
saved with plain Python (no Hadoop writes), so it runs on Windows without winutils.
"""
import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np  # noqa: E402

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


def scaled_matrix(scaler, sdf):
    from pyspark.ml.feature import VectorAssembler

    assembled = VectorAssembler(inputCols=ia.FEATURES, outputCol="features").transform(sdf)
    rows = scaler.transform(assembled).select("scaled").collect()
    return np.array([r["scaled"].toArray() for r in rows])


def main(argv=None, spark=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=ia.DATA / "sensors_course.csv")
    parser.add_argument("--out", default=ia.OUTPUT / "model")
    parser.add_argument("--master", default=None)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--units", type=int, default=64)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args(argv)

    own = spark is None
    spark = spark or session("iot-anomaly-train", args.master)
    try:
        sdf = ia.spark_load(spark, args.data)
        train, test = sdf.randomSplit([0.9, 0.1], seed=args.seed)
        scaler, params = ia.fit_scaler(train)
        Z_train = scaled_matrix(scaler, train)
        Z_test = scaled_matrix(scaler, test)
        master = spark.sparkContext.master
    finally:
        if own:
            spark.stop()

    t0 = time.time()
    model = ia.build_autoencoder(1, len(ia.FEATURES), units=args.units, seed=args.seed)
    X = ia.as_steps(Z_train)
    model.fit(X, X, epochs=args.epochs, batch_size=args.batch_size, verbose=0)
    err_train = ia.reconstruction_error(model, X)
    err_test = ia.reconstruction_error(model, ia.as_steps(Z_test))

    meta = {
        "rows_train": len(Z_train), "rows_test": len(Z_test),
        "epochs": args.epochs, "batch_size": args.batch_size, "units": args.units, "seed": args.seed,
        "threshold": ia.COURSE_THRESHOLD,
        "max_error_train": round(float(err_train.max()), 4),
        "max_error_test": round(float(err_test.max()), 4),
    }
    ia.save_artifacts(args.out, model, params, meta)
    print(f"master {master}: {len(Z_train)} train / {len(Z_test)} test rows, "
          f"fit {time.time() - t0:.0f}s")
    print(f"scaler mean {np.round(params['mean'], 3)} std {np.round(params['std'], 3)}")
    print(f"max reconstruction error: train {meta['max_error_train']}, test {meta['max_error_test']}, "
          f"threshold {meta['threshold']}")
    return meta


if __name__ == "__main__":
    main()
