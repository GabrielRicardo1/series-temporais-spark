"""PostgreSQL -> Airbyte -> Databricks: the transformations run after the tables land.

Everything here takes and returns Spark DataFrames, so the same functions run on
Databricks (tables in Unity Catalog) and locally (the landed snapshot in data/ or
the source database over JDBC).
"""
from __future__ import annotations

import os
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

DEFAULT_DSN = "host=localhost port=5435 dbname=postgresDSADB user=dbadmin password=dbadmin123"
JDBC_PACKAGE = "org.postgresql:postgresql:42.7.4"

# Columns Airbyte (destinations v2) adds to every table it writes.
AIRBYTE_COLUMNS = ("_airbyte_raw_id", "_airbyte_extracted_at", "_airbyte_meta", "_airbyte_generation_id")

# Types as Databricks shows them after the Airbyte sync (schemas in the course notebook output).
LANDED_SCHEMAS = {
    "dsa_clientes": ("_airbyte_raw_id string, _airbyte_extracted_at timestamp, _airbyte_meta string, "
                     "_airbyte_generation_id long, nome string, email string, cidade string, estado string, "
                     "telefone string, cliente_id long, data_cadastro date"),
    "dsa_vendas": ("_airbyte_raw_id string, _airbyte_extracted_at timestamp, _airbyte_meta string, "
                   "_airbyte_generation_id long, produto string, venda_id long, cliente_id long, "
                   "data_venda date, quantidade long, valor_total decimal(38,10)"),
}

# Column order and types of the source tables (sql/01_schema.sql).
CUSTOMER_COLUMNS = ["cliente_id", "nome", "email", "telefone", "cidade", "estado", "data_cadastro"]
SALE_COLUMNS = ["venda_id", "cliente_id", "data_venda", "valor_total", "produto", "quantidade"]
MONEY = "decimal(10,2)"
REVENUE = "decimal(12,2)"


def dsn() -> str:
    return os.environ.get("PIPELINE_DSN", DEFAULT_DSN)


# --- reading -------------------------------------------------------------------------

def read_landed(spark: SparkSession, table: str, folder: Path = DATA / "landed") -> DataFrame:
    """A table as Airbyte left it in Databricks, from the CSV snapshot."""
    return (spark.read.option("header", True).option("escape", '"')
            .schema(LANDED_SCHEMAS[table]).csv(str(folder / f"{table}.csv")))


def read_categories(spark: SparkSession, path: Path = DATA / "product_categories.csv") -> DataFrame:
    return spark.read.option("header", True).schema("produto string, categoria string").csv(str(path))


def jdbc_options(conninfo: str | None = None) -> dict:
    """libpq connection string -> options for spark.read.format('jdbc')."""
    parts = dict(item.split("=", 1) for item in (conninfo or dsn()).split())
    url = f"jdbc:postgresql://{parts.get('host', 'localhost')}:{parts.get('port', '5432')}/{parts['dbname']}"
    opts = {"url": url, "driver": "org.postgresql.Driver", "user": parts.get("user", "postgres")}
    if "password" in parts:
        opts["password"] = parts["password"]
    return opts


def read_postgres(spark: SparkSession, table: str, conninfo: str | None = None,
                  schema: str = "dbadmin") -> DataFrame:
    """Read a source table straight from PostgreSQL. Needs the driver in spark.jars.packages."""
    return spark.read.format("jdbc").options(dbtable=f"{schema}.{table}", **jdbc_options(conninfo)).load()


# --- cleaning --------------------------------------------------------------------------

def drop_airbyte_columns(df: DataFrame) -> DataFrame:
    return df.drop(*[c for c in AIRBYTE_COLUMNS if c in df.columns])


def latest_per_key(df: DataFrame, key: str) -> DataFrame:
    """One row per primary key, the most recently extracted one.

    In append mode every sync adds the table again; without this step totals double.
    """
    if "_airbyte_extracted_at" not in df.columns:
        return df.dropDuplicates([key])
    w = Window.partitionBy(key).orderBy(F.col("_airbyte_extracted_at").desc())
    return df.withColumn("_rn", F.row_number().over(w)).filter("_rn = 1").drop("_rn")


def clean_customers(df: DataFrame) -> DataFrame:
    df = drop_airbyte_columns(latest_per_key(df, "cliente_id"))
    return df.select(F.col("cliente_id").cast("int"), "nome", "email", "telefone", "cidade", "estado",
                     F.col("data_cadastro").cast("date"))


def clean_sales(df: DataFrame) -> DataFrame:
    """Back to the source types: Airbyte widens NUMERIC(10,2) to decimal(38,10)."""
    df = drop_airbyte_columns(latest_per_key(df, "venda_id"))
    return df.select(F.col("venda_id").cast("int"), F.col("cliente_id").cast("int"),
                     F.col("data_venda").cast("date"), F.col("valor_total").cast(MONEY),
                     "produto", F.col("quantidade").cast("int"))


def sync_info(df: DataFrame) -> DataFrame:
    """When each Airbyte sync wrote the table, and how many rows it brought."""
    return (df.withColumn("sync_id", F.get_json_object("_airbyte_meta", "$.sync_id").cast("int"))
            .groupBy("sync_id", "_airbyte_generation_id")
            .agg(F.min("_airbyte_extracted_at").alias("extracted_at"), F.count("*").alias("rows"))
            .orderBy("sync_id"))


def integrity(customers: DataFrame, sales: DataFrame, categories: DataFrame) -> dict[str, int]:
    """Checks that the source enforces and the lakehouse does not."""
    return {
        "duplicate_sale_ids": sales.count() - sales.select("venda_id").distinct().count(),
        "duplicate_customer_ids": customers.count() - customers.select("cliente_id").distinct().count(),
        "sales_without_customer": sales.join(customers, "cliente_id", "left_anti").count(),
        "products_without_category": sales.select("produto").distinct()
                                          .join(categories, "produto", "left_anti").count(),
        "sales_before_signup": sales.join(customers, "cliente_id")
                                    .filter(F.col("data_venda") < F.col("data_cadastro")).count(),
    }


# --- reports ---------------------------------------------------------------------------

def sales_summary(sales: DataFrame) -> DataFrame:
    return sales.agg(F.count("*").alias("numero_transacoes"),
                     F.round(F.avg("valor_total"), 2).cast(MONEY).alias("media_vendas"),
                     F.max("valor_total").alias("max_vendas"),
                     F.min("valor_total").alias("min_vendas"))


def revenue_by_product(sales: DataFrame) -> DataFrame:
    return (sales.groupBy("produto")
            .agg(F.sum("valor_total").cast(REVENUE).alias("faturamento"),
                 F.sum("quantidade").cast("int").alias("unidades"))
            .orderBy(F.col("faturamento").desc(), "produto"))


def top_products(sales: DataFrame, min_revenue: float = 130, n: int = 5) -> DataFrame:
    """The course query: products above a revenue floor, at most n of them."""
    return revenue_by_product(sales).filter(F.col("faturamento") > min_revenue).limit(n)


def revenue_by_category(sales: DataFrame, categories: DataFrame) -> DataFrame:
    return (sales.join(categories, "produto", "left")
            .fillna({"categoria": "sem categoria"})
            .groupBy("categoria")
            .agg(F.sum("valor_total").cast(REVENUE).alias("faturamento"),
                 F.countDistinct("produto").alias("produtos"))
            .orderBy(F.col("faturamento").desc(), "categoria"))


def build(customers_raw: DataFrame, sales_raw: DataFrame, categories: DataFrame) -> dict[str, DataFrame]:
    """Every table the pipeline produces, from the landed (or source) tables."""
    customers = clean_customers(customers_raw)
    sales = clean_sales(sales_raw)
    return {
        "clientes_tratados": customers,
        "vendas_tratadas": sales,
        "resumo_vendas": sales_summary(sales),
        "vendas_por_produto": revenue_by_product(sales),
        "top_produtos": top_products(sales),
        "vendas_por_categoria": revenue_by_category(sales, categories),
    }


def save_tables(tables: dict[str, DataFrame], schema: str, mode: str = "overwrite") -> list[str]:
    """saveAsTable into `schema` (dsa_work_env.dbadmin on Databricks, a local database here).

    Names get the dsa_ prefix of the course tables; none of them collides with the
    tables Airbyte writes (dsa_clientes, dsa_vendas).
    """
    names = []
    for name, df in tables.items():
        full = f"{schema}.dsa_{name}"
        df.write.mode(mode).saveAsTable(full)
        names.append(full)
    return names
