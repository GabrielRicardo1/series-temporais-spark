"""Forecast new hours from the observed series.

    python predict.py --history data/hourly_users.csv --new data/new_hours.csv \
        --out forecast.csv --hours 168

The interval comes from the saved validation backtest, so it is only measured
up to 168 hours ahead.
"""
import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))

import pandas as pd  # noqa: E402

import active_users as au  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--history", default=HERE / "data" / "hourly_users.csv")
    parser.add_argument("--new", default=HERE / "data" / "new_hours.csv")
    parser.add_argument("--out", required=True)
    parser.add_argument("--weeks", type=int, default=12)
    parser.add_argument("--hours", type=int, default=None, help="only the first N hours")
    parser.add_argument("--backtest", default=HERE / "output" / "backtest_validation.csv")
    args = parser.parse_args(argv)

    history = au.load_hourly(args.history)
    new = au.load_new_hours(args.new)
    if args.hours:
        new = new.iloc[:args.hours]
    ratios = None
    if Path(args.backtest).exists():
        results = pd.read_csv(args.backtest)
        model = f"hora da semana, {args.weeks} semanas"
        if model in set(results["model"]):
            ratios = au.interval_from_backtest(results, model)
    out = au.forecast_new_hours(history, new, weeks=args.weeks, ratios=ratios)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.round({"forecast": 1, "lo": 1, "hi": 1}).to_csv(args.out, index=False)
    print(f"{len(out)} hours written to {args.out}")


if __name__ == "__main__":
    main()
