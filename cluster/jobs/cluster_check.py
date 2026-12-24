"""Check that a job really spreads over the cluster's executors.

Inside the Docker cluster:
    docker exec spark-master spark-submit jobs/cluster_check.py --executors 2
On the native Windows cluster:
    python cluster/jobs/cluster_check.py --master spark://127.0.0.1:7077 --executors 2
"""
import argparse
import json
import os
import socket
import sys
import time
import urllib.request

from pyspark.sql import SparkSession


def rest(sc, path):
    url = f"{sc.uiWebUrl}/api/v1/applications/{sc.applicationId}/{path}"
    # the first call to the driver UI can take several seconds on a busy machine
    with urllib.request.urlopen(url, timeout=60) as resp:
        return json.load(resp)


def executors(sc):
    return [e for e in rest(sc, "executors") if e["id"] != "driver"]


def where_am_i(rows):
    n = sum(1 for _ in rows)
    yield socket.gethostname(), os.getpid(), n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--master", help="omit to use spark-defaults.conf")
    parser.add_argument("--executors", type=int, default=2)
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    builder = SparkSession.builder.appName("cluster-check")
    if args.master:
        builder = builder.master(args.master)
        if args.master.startswith("spark://127.0.0.1"):
            builder = (builder.config("spark.driver.host", "127.0.0.1")
                       .config("spark.driver.bindAddress", "127.0.0.1"))
    spark = builder.getOrCreate()
    sc = spark.sparkContext
    sc.setLogLevel("WARN")

    deadline = time.time() + args.timeout
    while len(executors(sc)) < args.executors and time.time() < deadline:
        time.sleep(2)
    found = executors(sc)
    print(f"master {sc.master}, executors registered: {len(found)}")

    parts = sc.parallelize(range(400_000), 4 * args.executors).mapPartitions(where_am_i).collect()
    hosts = sorted({h for h, _, _ in parts})
    print(f"partitions: {len(parts)}, rows: {sum(n for *_, n in parts)}, task hosts: {hosts}")

    counts = (spark.range(1_000_000).selectExpr("id % 7 AS k").groupBy("k").count()
              .orderBy("k").collect())
    assert sum(r["count"] for r in counts) == 1_000_000

    busy = 0
    for e in executors(sc):
        print(f"  executor {e['id']:>2}  {e['hostPort']:<24} cores {e['totalCores']}  tasks {e['totalTasks']}")
        busy += e["totalTasks"] > 0
    spark.stop()

    if busy < args.executors:
        print(f"FAIL: expected tasks on {args.executors} executors, got {busy}")
        sys.exit(1)
    print("OK")


if __name__ == "__main__":
    main()
