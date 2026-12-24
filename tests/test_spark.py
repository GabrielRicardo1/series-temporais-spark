import time

import pytest
from pyspark.sql import functions as F

pytestmark = pytest.mark.spark


def test_event_time_window(spark):
    df = spark.createDataFrame(
        [("2024-01-01 00:00:10", 1), ("2024-01-01 00:00:50", 2), ("2024-01-01 00:01:05", 3)],
        ["ts", "v"]).withColumn("ts", F.to_timestamp("ts"))
    out = (df.groupBy(F.window("ts", "1 minute")).agg(F.sum("v").alias("total"))
           .orderBy("window").collect())
    assert [r.total for r in out] == [3, 3]


@pytest.mark.writes
def test_parquet_roundtrip(spark, tmp_path):
    spark.range(100).write.parquet(str(tmp_path / "p"))
    assert spark.read.parquet(str(tmp_path / "p")).count() == 100


@pytest.mark.writes
def test_structured_streaming_with_watermark(spark, tmp_path):
    query = (spark.readStream.format("rate").option("rowsPerSecond", 50).load()
             .withWatermark("timestamp", "2 seconds")
             .groupBy(F.window("timestamp", "1 second")).count()
             .writeStream.format("memory").queryName("rate_windows").outputMode("update")
             .option("checkpointLocation", str(tmp_path / "ck")).start())
    try:
        deadline = time.time() + 60
        while time.time() < deadline and spark.sql("select * from rate_windows").count() == 0:
            time.sleep(1)
    finally:
        query.stop()
    assert spark.sql("select * from rate_windows").count() > 0
