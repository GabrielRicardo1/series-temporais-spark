"""Backtest of the food industry's monthly electricity demand in every state, distributed with Spark.

    python jobs/state_backtest.py                              # local[*]
    spark-submit --master spark://127.0.0.1:7077 jobs/state_backtest.py
    docker exec spark-master spark-submit projects/05-energy-demand/jobs/state_backtest.py \
        --out /opt/spark/output/05-energy-demand

Each state is one pandas group fitted on an executor (groupBy + applyInPandas).
The result is collected to the driver and written with pandas, so the job needs
no Hadoop writes and runs on Windows without winutils.
"""
import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import energy_demand as ed  # noqa: E402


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
    """`spark`: an existing session to reuse (left running), as in the tests."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=HERE.parent / "output")
    parser.add_argument("--master", default=None)
    parser.add_argument("--initial", type=int, default=84, help="months before the first origin")
    parser.add_argument("--horizon", type=int, default=12)
    parser.add_argument("--step", type=int, default=3)
    parser.add_argument("--no-auto", action="store_true", help="skip the AIC-selected SARIMA")
    parser.add_argument("--states", nargs="*", default=None, help="subset, for quick runs")
    args = parser.parse_args(argv)

    food, temp = ed.load_food(), ed.load_temperature()
    states = args.states or ed.complete_states(food)

    own = spark is None
    spark = spark or session("food-energy-backtest", args.master)
    try:
        t0 = time.time()
        sdf = ed.to_long(spark, food, temp, states)
        res = ed.state_backtest(sdf, args.initial, args.horizon, args.step,
                                auto=not args.no_auto, partitions=len(states)).toPandas()
        elapsed = time.time() - t0
        master = spark.sparkContext.master
    finally:
        if own:
            spark.stop()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = res.sort_values(["uf", "model", "origin", "h"])
    res.to_csv(out / "state_backtest.csv", index=False, float_format="%.6g")

    table = ed.summarize(res, by=("uf", "model"))["mape"].unstack()
    print(f"master {master}: {len(states)} states, {res['origin'].nunique()} origins, "
          f"{elapsed:.0f}s")
    print(table.round(2).to_string())
    return res


if __name__ == "__main__":
    main()
