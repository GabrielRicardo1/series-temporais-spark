"""Load the saved PipelineModel and forecast the months after the training data.

    spark-submit jobs/deploy.py --model output/model --months 6 --out output/forecast.csv
    python jobs/deploy.py --dates 2025-01 2025-02 2025-03

Without --dates the months follow the last month recorded by train.py.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import sales  # noqa: E402


def main(argv=None, spark=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=HERE.parent / "output" / "model")
    parser.add_argument("--months", type=int, default=6)
    parser.add_argument("--dates", nargs="*", default=None, help="YYYY-MM months to forecast")
    parser.add_argument("--out", default=HERE.parent / "output" / "forecast.csv")
    parser.add_argument("--master", default=None)
    args = parser.parse_args(argv)

    from pyspark.ml import PipelineModel

    months = args.dates
    if not months:
        meta = json.loads(Path(args.model, "training.json").read_text())
        months = sales.next_months(meta["last_month"] + "-01", args.months)

    own = spark is None
    spark = spark or sales.spark_session("sales-deploy", args.master)
    try:
        model = PipelineModel.load(str(args.model))
        pred = (model.transform(sales.months_frame(spark, months))
                .select("date", "forecast").orderBy("date").toPandas())
    finally:
        if own:
            spark.stop()
    pred["date"] = pred["date"].astype(str).str[:7]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pred.round({"forecast": 1}).to_csv(args.out, index=False)
    print(pred.to_string(index=False))


if __name__ == "__main__":
    main()
