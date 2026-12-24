import os
import shutil
import sys
from pathlib import Path


def local_writes_supported():
    """Spark writes (parquet, checkpoints, streaming) need winutils.exe on Windows."""
    if os.name != "nt":
        return True
    home = os.environ.get("HADOOP_HOME")
    if home and (Path(home) / "bin" / "winutils.exe").exists():
        return True
    return shutil.which("winutils.exe") is not None


def get_spark(app="series-temporais", partitions=4, **conf):
    from pyspark.sql import SparkSession

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    builder = (SparkSession.builder.master("local[*]").appName(app)
               .config("spark.sql.shuffle.partitions", str(partitions))
               .config("spark.sql.session.timeZone", "UTC")
               .config("spark.ui.showConsoleProgress", "false"))
    for key, value in conf.items():
        builder = builder.config(key, value)
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark
