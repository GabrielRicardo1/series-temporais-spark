"""Course dataset checks, real yield effects and backtest, and one note per crop, in one Spark application.

    python jobs/crop_report.py                                   # local[*]
    spark-submit --master spark://127.0.0.1:7077 jobs/crop_report.py
    docker exec spark-master spark-submit projects/09-crop-growth/jobs/crop_report.py \
        --out /opt/spark/output/09-crop-growth

The notes are written by TemplateWriter unless --writer hf is given (it needs
torch and transformers on every executor). Results are collected to the driver
and written with pandas, so the job needs no Hadoop writes.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import crop_growth as cg  # noqa: E402
import crop_notes as iw  # noqa: E402


def session(app, master=None):
    from pyspark.sql import SparkSession

    builder = (SparkSession.builder.appName(app)
               .config("spark.sql.session.timeZone", "UTC")
               .config("spark.sql.shuffle.partitions", "8")
               .config("spark.ui.showConsoleProgress", "false"))
    # spark-submit sets the master itself; plain `python jobs/x.py` falls back to local
    if master or "PYSPARK_GATEWAY_PORT" not in os.environ:
        builder = builder.master(master or "local[*]")
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def course_part(spark, path, n_perm):
    from pyspark.sql import functions as F

    df = cg.load_course(spark, path).cache()
    reg = cg.course_regression(df)
    perm, _ = cg.best_cell_permutation(spark, df, n_perm=n_perm)
    split = cg.split_half(cg.cell_means(df.filter(F.month("data") <= 6)), cg.cell_means(df.filter(F.month("data") > 6)))
    days = df.groupBy("cultura").count().toPandas().set_index("cultura")["count"]
    stats = cg.course_july_stats(df)
    return reg, perm, split, iw.course_facts(reg, perm, split, days), cg.course_prompt(stats)


def real_part(spark, data, origins):
    yields, munis, climate = cg.load_real(spark, data)
    season = cg.season_climate(cg.climate_anomalies(climate))
    panel = cg.panel(yields, munis, season).cache()
    det = cg.detrended(panel)
    sy = cg.state_years(det)
    effects = cg.year_level_effects(sy)
    pred = cg.backtest(spark, panel, origins)
    per_year, scores = cg.backtest_scores(pred)
    from pyspark.sql import functions as F

    counts = panel.groupBy("state", "crop").agg(F.countDistinct("code").alias("n")).toPandas()
    n_munis = {(r.state, r.crop): int(r.n) for r in counts.itertuples()}
    return sy, effects, per_year, scores, iw.real_facts(effects, scores, n_munis, cg.WINDOW_LABEL)


def main(argv=None, spark=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=cg.DATA)
    parser.add_argument("--out", default=HERE.parent / "output")
    parser.add_argument("--master", default=None)
    parser.add_argument("--permutations", type=int, default=500)
    parser.add_argument("--origins", type=int, nargs=2, default=(min(cg.ORIGINS), max(cg.ORIGINS)),
                        metavar=("FIRST", "LAST"))
    parser.add_argument("--writer", choices=["template", "hf"], default="template")
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    args = parser.parse_args(argv)

    own = spark is None
    spark = spark or session("crop-report", args.master)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    reg, perm, split, cfacts, prompt = course_part(spark, Path(args.data) / "course_dataset.csv", args.permutations)
    sy, effects, per_year, scores, rfacts = real_part(spark, args.data, range(args.origins[0], args.origins[1] + 1))
    spec = {"kind": "template"} if args.writer == "template" else {"kind": "hf", "model": args.model}
    notes = iw.notes_table(iw.write_notes(spark, cfacts + rfacts, spec))

    reg.round(5).to_csv(out / "course_regression.csv", index=False)
    perm.round(5).to_csv(out / "course_permutation.csv", index=False)
    split.round(4).to_csv(out / "course_split_half.csv", index=False)
    sy.round(5).to_csv(out / "state_years.csv", index=False)
    effects.round(4).to_csv(out / "year_level_effects.csv", index=False)
    per_year.round(2).to_csv(out / "backtest_by_year.csv", index=False)
    scores.round(3).to_csv(out / "backtest_scores.csv", index=False)
    (out / "course_prompt.txt").write_text(prompt, encoding="utf-8")
    (out / "facts.json").write_text(json.dumps(cfacts + rfacts, ensure_ascii=False, indent=1), encoding="utf-8")
    notes.drop(columns="facts").to_csv(out / f"notes_{args.writer}.csv", index=False)

    elapsed = time.perf_counter() - t0
    print(f"{len(notes)} notes, {int(notes['n_unsupported'].sum())} unsupported numbers, {elapsed:.0f} s")
    print(scores.round(2).to_string(index=False))
    if own:
        spark.stop()
    return {"notes": notes, "scores": scores, "effects": effects}


if __name__ == "__main__":
    main()
