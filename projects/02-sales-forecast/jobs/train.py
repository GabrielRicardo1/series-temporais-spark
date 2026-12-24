"""Train the seasonal pipeline on a monthly sales CSV and save it as a Spark PipelineModel.

    spark-submit jobs/train.py --data data/sales.csv --model output/model
    python jobs/train.py                 # same thing, local[*]

The last --holdout months are scored first (fit on what comes before them),
then the model is refitted on everything and saved. Saving uses Hadoop file
APIs, which on Windows need winutils.exe.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import sales  # noqa: E402


def read_sales(spark, path):
    from pyspark.sql import functions as F

    raw = spark.read.csv(str(path), header=True, inferSchema=False)
    sdf = raw.select(F.to_date(F.concat(F.col("Date"), F.lit("-01"))).alias("date"),
                     F.col("Sales").cast("double").alias("sales"))
    return sales.add_calendar(sdf).orderBy("date")


def holdout_scores(sdf, holdout, window):
    from pyspark.sql import functions as F

    t_cut = sdf.agg(F.max("t")).first()[0] - holdout
    model = sales.fit_seasonal(sdf.filter(F.col("t") <= t_cut), window)
    pred = model.transform(sdf.filter(F.col("t") > t_cut)).select("sales", "forecast").toPandas()
    err = pred["sales"] - pred["forecast"]
    return {"months": int(len(pred)), "mae": float(err.abs().mean()),
            "rmse": float((err ** 2).mean() ** 0.5),
            "mape": float((err.abs() / pred["sales"]).mean() * 100)}


def main(argv=None, spark=None):
    """`spark`: an existing session to reuse (left running), as in the tests."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=HERE.parent / "data" / "sales.csv")
    parser.add_argument("--model", default=HERE.parent / "output" / "model")
    parser.add_argument("--window", type=int, default=84, help="months used in each fit")
    parser.add_argument("--holdout", type=int, default=12)
    parser.add_argument("--master", default=None)
    args = parser.parse_args(argv)

    own = spark is None
    spark = spark or sales.spark_session("sales-train", args.master)
    try:
        sdf = read_sales(spark, args.data).cache()
        scores = holdout_scores(sdf, args.holdout, args.window)
        print(f"last {scores['months']} months held out: MAE {scores['mae']:.1f}, "
              f"RMSE {scores['rmse']:.1f}, MAPE {scores['mape']:.1f}%")

        model = sales.fit_seasonal(sdf, args.window)
        model.write().overwrite().save(str(args.model))
        last = sdf.agg({"date": "max"}).first()[0]
        effects = sales.seasonal_effects(model)
        meta = {"last_month": last.strftime("%Y-%m"), "window": args.window,
                "holdout": scores, "monthly_growth": effects["monthly_growth"]}
        Path(args.model, "training.json").write_text(json.dumps(meta, indent=2))
        print(f"model saved to {args.model} (data up to {meta['last_month']})")
    finally:
        if own:
            spark.stop()


if __name__ == "__main__":
    main()
