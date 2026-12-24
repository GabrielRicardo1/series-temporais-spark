"""Test battery per stock and pairwise Granger tests for the Dow 30, distributed with Spark.

    python jobs/dow_tests.py                                   # local[*]
    spark-submit --master spark://127.0.0.1:7077 jobs/dow_tests.py
    docker exec spark-master spark-submit projects/04-stock-statistics/jobs/dow_tests.py \
        --out /opt/spark/output/04-stock-statistics

Results are collected to the driver and written with pandas (two small CSVs),
so the job needs no Hadoop writes and runs on Windows without winutils.
"""
import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import stock_stats as ss  # noqa: E402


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
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=ss.DATA)
    parser.add_argument("--out", default=HERE.parent / "output")
    parser.add_argument("--master", default=None)
    parser.add_argument("--lags", type=int, default=1)
    parser.add_argument("--tickers", nargs="*", default=None, help="subset, for quick runs")
    args = parser.parse_args(argv)

    prices = ss.load_prices("adj_close", Path(args.data))
    if args.tickers:
        prices = prices[[*args.tickers, ss.MARKET]]
    returns = ss.log_returns(prices)

    own = spark is None
    spark = spark or session("dow-tests", args.master)
    try:
        t0 = time.time()
        battery = ss.spark_battery(ss.to_long(spark, prices)).toPandas()
        t1 = time.time()
        granger = ss.spark_pairwise_granger(spark, returns, lags=args.lags).toPandas()
        t2 = time.time()
        master = spark.sparkContext.master
    finally:
        if own:
            spark.stop()

    granger["bh"], granger["p_bh"] = ss.bh_reject(granger["p"])
    granger["bh_market"], granger["p_market_bh"] = ss.bh_reject(granger["p_market"])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    battery.sort_values("ticker").to_csv(out / "battery.csv", index=False, float_format="%.6g")
    granger.sort_values(["y", "x"]).to_csv(out / "granger_pairs.csv", index=False,
                                           float_format="%.6g")

    n = len(granger)
    print(f"master {master}: battery {t1 - t0:.1f}s for {len(battery)} tickers, "
          f"granger {t2 - t1:.1f}s for {n} pairs")
    print(f"p < 0.05 without market: {(granger['p'] < 0.05).sum()} of {n}, "
          f"after BH: {granger['bh'].sum()}")
    print(f"p < 0.05 with market lags: {(granger['p_market'] < 0.05).sum()} of {n}, "
          f"after BH: {granger['bh_market'].sum()}")
    return battery, granger


if __name__ == "__main__":
    main()
