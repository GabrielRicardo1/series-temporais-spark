import datetime as dt
from decimal import Decimal
from pathlib import Path

import pytest
from pyspark.sql import functions as F

import pipeline as pl

pytestmark = pytest.mark.spark

SQL = Path(__file__).parent / "sql"


@pytest.fixture(scope="module")
def landed(spark):
    return {t: pl.read_landed(spark, t) for t in pl.LANDED_SCHEMAS}


@pytest.fixture(scope="module")
def categories(spark):
    return pl.read_categories(spark)


@pytest.fixture(scope="module")
def tables(landed, categories):
    return pl.build(landed["dsa_clientes"], landed["dsa_vendas"], categories)


def rows(df):
    return [tuple(r) for r in df.collect()]


def test_landed_snapshot_keeps_airbyte_columns_and_types(landed):
    sales = landed["dsa_vendas"]
    assert sales.columns[:4] == list(pl.AIRBYTE_COLUMNS)
    assert dict(sales.dtypes)["valor_total"] == "decimal(38,10)"
    assert sales.count() == 6 and landed["dsa_clientes"].count() == 5


def test_the_two_tables_came_from_different_syncs(landed):
    sales = rows(pl.sync_info(landed["dsa_vendas"]))
    customers = rows(pl.sync_info(landed["dsa_clientes"]))
    assert [(s, g, n) for s, g, _, n in sales] == [(1, 0, 6)]
    assert [(s, g, n) for s, g, _, n in customers] == [(2, 1, 5)]
    gap = customers[0][2] - sales[0][2]
    assert dt.timedelta(minutes=31) < gap < dt.timedelta(minutes=32)


def test_clean_sales_restores_source_types(tables):
    sales = tables["vendas_tratadas"]
    assert sales.columns == pl.SALE_COLUMNS
    assert dict(sales.dtypes)["valor_total"] == "decimal(10,2)"
    assert not set(pl.AIRBYTE_COLUMNS) & set(sales.columns)
    assert sales.agg({"valor_total": "sum"}).first()[0] == Decimal("900.00")


def test_append_mode_duplicates_are_dropped(spark, landed):
    sales = landed["dsa_vendas"]
    resync = sales.withColumn("_airbyte_extracted_at",
                              sales["_airbyte_extracted_at"] + F.expr("INTERVAL 1 DAY"))
    doubled = sales.unionByName(resync)
    assert doubled.count() == 12
    clean = pl.clean_sales(doubled)
    assert clean.count() == 6
    assert pl.revenue_by_product(clean).first()["faturamento"] == Decimal("300.00")


def test_reports_match_the_course_numbers(tables):
    assert rows(tables["resumo_vendas"]) == [(6, Decimal("150.00"), Decimal("300.00"), Decimal("50.00"))]
    by_product = rows(tables["vendas_por_produto"])
    assert [p for p, _, _ in by_product] == ["Notebook", "Monitor", "Smartphone", "Mouse", "Teclado", "Livro"]
    assert sum(v for _, v, _ in by_product) == Decimal("900.00")


def test_top_five_returns_three_products(tables, landed):
    assert [p for p, _, _ in rows(tables["top_produtos"])] == ["Notebook", "Monitor", "Smartphone"]
    sales = pl.clean_sales(landed["dsa_vendas"])
    assert pl.top_products(sales, min_revenue=0, n=5).count() == 5


def test_revenue_by_category(tables):
    assert rows(tables["vendas_por_categoria"]) == [
        ("Eletrônicos", Decimal("450.00"), 2),
        ("Periféricos", Decimal("400.00"), 3),
        ("Livros", Decimal("50.00"), 1),
    ]


def test_integrity_on_the_snapshot(tables, categories):
    checks = pl.integrity(tables["clientes_tratados"], tables["vendas_tratadas"], categories)
    assert checks == {"duplicate_sale_ids": 0, "duplicate_customer_ids": 0, "sales_without_customer": 0,
                      "products_without_category": 0, "sales_before_signup": 6}


def test_integrity_catches_orphans_and_unknown_products(spark, tables, categories):
    extra = spark.createDataFrame(
        [(7, 99, dt.date(2024, 11, 22), Decimal("10.00"), "Cabo", 1)],
        tables["vendas_tratadas"].schema)
    checks = pl.integrity(tables["clientes_tratados"], tables["vendas_tratadas"].unionByName(extra), categories)
    assert checks["sales_without_customer"] == 1
    assert checks["products_without_category"] == 1
    by_category = dict((c, v) for c, v, _ in rows(pl.revenue_by_category(
        tables["vendas_tratadas"].unionByName(extra), categories)))
    assert by_category["sem categoria"] == Decimal("10.00")


def test_jdbc_options_from_libpq_string():
    opts = pl.jdbc_options("host=db port=5435 dbname=postgresDSADB user=dbadmin password=x")
    assert opts["url"] == "jdbc:postgresql://db:5435/postgresDSADB"
    assert (opts["user"], opts["password"]) == ("dbadmin", "x")


@pytest.mark.writes
def test_save_tables(spark, tables, tmp_path):
    spark.sql(f"CREATE DATABASE IF NOT EXISTS pipeline_test LOCATION '{(tmp_path / 'db').as_posix()}'")
    reports = {k: tables[k] for k in ("vendas_por_produto", "vendas_por_categoria")}
    names = pl.save_tables(reports, "pipeline_test")
    assert names == ["pipeline_test.dsa_vendas_por_produto", "pipeline_test.dsa_vendas_por_categoria"]
    assert spark.table(names[0]).count() == 6
    spark.sql("DROP DATABASE pipeline_test CASCADE")


# --- source database (PIPELINE_DSN): local PostgreSQL or the CI service --------------

@pytest.fixture(scope="module")
def source():
    psycopg = pytest.importorskip("psycopg")
    try:
        conn = psycopg.connect(pl.dsn(), autocommit=True, connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("no PostgreSQL at PIPELINE_DSN")
    conn.execute("DROP SCHEMA IF EXISTS dbadmin CASCADE")
    for name in ("01_schema.sql", "02_seed.sql"):
        conn.execute((SQL / name).read_text(encoding="utf-8"))
    yield conn
    conn.close()


def test_source_matches_the_landed_snapshot(source, tables):
    src_sales = source.execute(
        "SELECT venda_id, cliente_id, data_venda, valor_total, produto, quantidade "
        "FROM dbadmin.dsa_vendas ORDER BY venda_id").fetchall()
    assert src_sales == sorted(rows(tables["vendas_tratadas"]))
    src_customers = source.execute(
        "SELECT cliente_id, nome, email, telefone, cidade, estado FROM dbadmin.dsa_clientes "
        "ORDER BY cliente_id").fetchall()
    assert src_customers == sorted(r[:6] for r in rows(tables["clientes_tratados"]))


def test_signup_date_is_the_load_date(source):
    dates = source.execute("SELECT DISTINCT data_cadastro FROM dbadmin.dsa_clientes").fetchall()
    assert dates == source.execute("SELECT CURRENT_DATE").fetchall()
    first_sale = source.execute("SELECT min(data_venda) FROM dbadmin.dsa_vendas").fetchone()[0]
    assert first_sale < dates[0][0]


def test_source_rejects_what_the_lakehouse_accepts(source):
    psycopg = pytest.importorskip("psycopg")
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        source.execute("INSERT INTO dbadmin.dsa_vendas (cliente_id, data_venda, valor_total, produto, quantidade) "
                       "VALUES (99, '2024-11-22', 10.00, 'Cabo', 1)")
