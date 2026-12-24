"""Run an open model inside Spark tasks: the course prompt as the course sends it, and one note per facts dict.

    python jobs/llm_notes.py --model Qwen/Qwen2.5-0.5B-Instruct
    python jobs/llm_notes.py --model Qwen/Qwen2.5-1.5B-Instruct --dtype bfloat16 --tasks course
    spark-submit --master spark://127.0.0.1:7077 jobs/llm_notes.py --model Qwen/Qwen2.5-0.5B-Instruct

Reads output/facts.json and output/course_prompt.txt, written by crop_report.py.
Needs torch and transformers on the executors; the model is downloaded from
Hugging Face on first use. Each task loads its own copy, so --partitions sets
how many copies are in memory at once.
"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import crop_notes as iw  # noqa: E402
from crop_growth import shipped_by_value  # noqa: E402
from crop_report import session  # noqa: E402


def _ask_partition(spec):
    def run(batches):
        writer = None
        for pdf in batches:
            if writer is None:
                writer = iw.make_writer(spec)
            answers, secs = [], []
            for prompt in pdf["prompt"]:
                t = time.perf_counter()
                answers.append(writer.chat([{"role": "user", "content": prompt}]))
                secs.append(time.perf_counter() - t)
            yield pdf.assign(model=writer.name, answer=answers, seconds=secs)
    return run


def ask(spark, prompts, spec, partitions=1):
    """Plain prompts (no system message), answered inside Spark tasks."""
    df = spark.createDataFrame(list(prompts.items()), "id string, prompt string").repartition(partitions)
    with shipped_by_value():
        out = df.mapInPandas(_ask_partition(spec), "id string, prompt string, model string, answer string, seconds double")
    return out.toPandas()


def main(argv=None, spark=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--dtype", default="float32")
    parser.add_argument("--out", default=HERE.parent / "output")
    parser.add_argument("--master", default=None)
    parser.add_argument("--partitions", type=int, default=1)
    parser.add_argument("--tasks", nargs="+", choices=["course", "facts", "rewrite"],
                        default=["course", "facts", "rewrite"])
    args = parser.parse_args(argv)

    own = spark is None
    spark = spark or session("llm-notes", args.master)
    out = Path(args.out)
    tag = args.model.split("/")[-1]
    spec = {"kind": "hf", "model": args.model, "dtype": args.dtype}

    if "course" in args.tasks:
        prompt = (out / "course_prompt.txt").read_text(encoding="utf-8")
        course = ask(spark, {"course_prompt": prompt}, spec, partitions=1)
        course["unsupported"] = course["answer"].map(lambda a: "; ".join(iw.unsupported(a, {"prompt": prompt})))
        course.drop(columns="prompt").to_csv(out / f"course_prompt_answer_{tag}.csv", index=False)
        print(course["answer"].iloc[0])

    facts = json.loads((out / "facts.json").read_text(encoding="utf-8"))
    for mode in ("facts", "rewrite"):
        if mode not in args.tasks:
            continue
        notes = iw.notes_table(iw.write_notes(spark, facts, {**spec, "mode": mode}, partitions=args.partitions))
        name = f"notes_{tag}.csv" if mode == "facts" else f"notes_{tag}_rewrite.csv"
        notes.drop(columns="facts").to_csv(out / name, index=False)
        print(f"{mode}: {len(notes)} notes, {int(notes['n_unsupported'].sum())} unsupported numbers, "
              f"{notes['seconds'].sum():.0f} s of generation")
    if own:
        spark.stop()
    return out


if __name__ == "__main__":
    main()
