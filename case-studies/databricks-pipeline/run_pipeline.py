"""Run the pipeline outside Databricks.

    python run_pipeline.py                     # landed snapshot in data/landed
    python run_pipeline.py --source postgres   # source tables over JDBC (PIPELINE_DSN)
    python run_pipeline.py --save-tables       # also saveAsTable into a local metastore

Reports go to output/ as CSV.
"""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]

import pipeline as pl  # noqa: E402
from tslib.spark import get_spark  # noqa: E402


def jdbc_conf():
    """The PostgreSQL driver from Maven. On Windows, Spark cannot ship a downloaded
    jar without winutils, so once Ivy has cached it the jar goes on the driver
    classpath instead (local mode: the driver is the only JVM)."""
    if os.name == "nt":
        name = pl.JDBC_PACKAGE.replace(":", "_", 1).replace(":", "-") + ".jar"
        for ivy in sorted(Path.home().glob(".ivy2*"), reverse=True):
            jar = ivy / "jars" / name
            if jar.exists():
                return {"spark.driver.extraClassPath": str(jar)}
    return {"spark.jars.packages": pl.JDBC_PACKAGE}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["landed", "postgres"], default="landed")
    ap.add_argument("--out", type=Path, default=HERE / "output")
    ap.add_argument("--save-tables", action="store_true", help="needs Hadoop writes (winutils on Windows)")
    args = ap.parse_args(argv)

    conf = {"spark.ui.enabled": "false"}
    if args.source == "postgres":
        conf.update(jdbc_conf())
    if args.save_tables:
        conf["spark.sql.warehouse.dir"] = str(HERE / "spark-warehouse")
    spark = get_spark("databricks-pipeline", partitions=2, **conf)

    if args.source == "postgres":
        customers = pl.read_postgres(spark, "dsa_clientes")
        sales = pl.read_postgres(spark, "dsa_vendas")
    else:
        customers = pl.read_landed(spark, "dsa_clientes")
        sales = pl.read_landed(spark, "dsa_vendas")
    categories = pl.read_categories(spark)

    tables = pl.build(customers, sales, categories)
    checks = pl.integrity(tables["clientes_tratados"], tables["vendas_tratadas"], categories)
    print("checks:", checks)

    args.out.mkdir(parents=True, exist_ok=True)
    suffix = "" if args.source == "landed" else f"_{args.source}"
    for name in ("resumo_vendas", "vendas_por_produto", "top_produtos", "vendas_por_categoria"):
        df = tables[name].toPandas()
        df.to_csv(args.out / f"{name}{suffix}.csv", index=False)
        print(f"\n{name}\n{df.to_string(index=False)}")

    if args.save_tables:
        spark.sql("CREATE DATABASE IF NOT EXISTS dbadmin")
        print("\nsaved:", ", ".join(pl.save_tables(tables, "dbadmin")))
    spark.stop()


if __name__ == "__main__":
    main()
