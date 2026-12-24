"""Course regression and mix-adjusted price index for the house sales, trained with Spark ML.

The course pipeline uses the whole file, to reproduce the course numbers; the index uses
the real sales only (up to irregular_sales.REAL_END, the rest repeats the year before).

    python jobs/train.py                                       # local[*]
    spark-submit --master spark://127.0.0.1:7077 jobs/train.py
    docker exec spark-master spark-submit projects/06-irregular-series/jobs/train.py \
        --out /opt/spark/output/06-irregular-series

Everything runs as DataFrame and ML operations, with no Python UDF, so the workers only
need to read the CSV. Results are collected to the driver and written with pandas; only
--model-dir writes through Spark (Hadoop), which needs winutils on Windows.
"""
import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import irregular_sales as irr  # noqa: E402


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


def main(argv=None, spark=None):
    import pandas as pd
    from pyspark.ml.evaluation import RegressionEvaluator

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=irr.DATA / "sales.csv")
    parser.add_argument("--out", default=HERE.parent / "output")
    parser.add_argument("--master", default=None)
    parser.add_argument("--bedrooms", type=float, default=4.0,
                        help="bedrooms fed to the course forecast for the next month")
    parser.add_argument("--model-dir", default=None, help="save the course pipeline with Spark")
    args = parser.parse_args(argv)

    own = spark is None
    spark = spark or session("irregular-sales", args.master)
    try:
        t0 = time.time()
        sales = irr.to_spark(spark, Path(args.data)).cache()
        n_sales = sales.count()

        monthly = irr.spark_course_monthly(sales)
        train, test = irr.spark_course_split(monthly)
        model = irr.spark_course_pipeline().fit(train)
        pred = model.transform(test)
        mae = RegressionEvaluator(labelCol="log_price", metricName="mae").evaluate(pred)

        last = monthly.agg({"date": "max"}).first()[0]
        nxt = pd.Timestamp(last) + pd.offsets.MonthEnd(1)
        new = spark.createDataFrame([(args.bedrooms, nxt.year, nxt.month)], irr.COURSE_FEATURES)
        log_fc = model.transform(new).first()["prediction"]
        t1 = time.time()

        from pyspark.sql import functions as F

        real = sales.filter(F.col("date") <= F.lit(irr.REAL_END.strftime("%Y-%m-%d")).cast("timestamp"))
        index, effects, _ = irr.spark_hedonic_index(real)
        t2 = time.time()
        master = spark.sparkContext.master
        if args.model_dir:
            model.write().overwrite().save(str(args.model_dir))
        sales.unpersist()
    finally:
        if own:
            spark.stop()

    import numpy as np

    course = pd.DataFrame([{"sales": n_sales, "index_months": len(index), "test_mae_log": mae,
                            "forecast_month": nxt.strftime("%Y-%m"), "bedrooms": args.bedrooms,
                            "forecast_price": float(np.exp(log_fc))}])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    course.to_csv(out / "spark_course.csv", index=False, float_format="%.6f")
    index.to_csv(out / "spark_index.csv", float_format="%.8f")
    irr.segment_effects_table(effects).to_csv(out / "spark_effects.csv", float_format="%.8f")

    print(f"master {master}: course pipeline {t1 - t0:.1f}s, index {t2 - t1:.1f}s, {n_sales} sales")
    print(f"course test MAE (log) {mae:.6f}; {nxt:%Y-%m} with {args.bedrooms:g} bedrooms: "
          f"{np.exp(log_fc):,.2f}")
    return course, index, effects


if __name__ == "__main__":
    main()
