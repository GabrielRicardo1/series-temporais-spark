# PostgreSQL, Airbyte and Databricks pipeline

**English** · [Português](README.pt-BR.md)

First part of the course's end-to-end Databricks project, chapters 19 and 20. A PostgreSQL database plays the source system, with a customers table and a sales table. Airbyte copies both into Databricks, and a notebook there computes revenue by product and saves the result as a table in the `dsa_work_env` catalog. The second part of the project is not in this repository.

```mermaid
flowchart LR
    pg[(PostgreSQL<br/>dbadmin.dsa_clientes<br/>dbadmin.dsa_vendas)] -->|Airbyte| raw[Databricks<br/>dsa_work_env.dbadmin<br/>tables as landed]
    csv[product_categories.csv] --> raw
    raw -->|pipeline.py| out[clean sales<br/>revenue by product<br/>and by category]
```

I did not use a Databricks account or install Airbyte. The course notebook was exported with its outputs, and two of them show the full tables as Airbyte left them in Databricks, with the control columns and the types. I saved those outputs in [data/landed/](data/landed) and wrote the transformations in plain PySpark, so they run the same there and here. The source runs on a local PostgreSQL and in CI.

Notebook (in Portuguese): [01_pipeline.ipynb](01_pipeline.ipynb)

## What came out of it

- Airbyte writes `valor_total`, a `NUMERIC(10,2)` in the source, as `decimal(38,10)`. Revenue by product inherits `decimal(38,10)`, the average comes out as `decimal(38,14)`, and the course ends up casting to `float` to make the table readable. The pipeline casts the column back to `decimal(10,2)` during cleaning and the sums stay in `decimal(12,2)`.
- The two tables came from different syncs: sales at 22:02 (sync 1) and customers at 22:33 (sync 2, generation 1). In the source a foreign key guarantees every sale has a customer; in Databricks nothing does, least of all with copies taken at different times. `integrity()` checks for sales without a customer, duplicate keys and products without a category before the reports run.
- All six sales happen before the customer's signup date. `data_cadastro` defaults to `CURRENT_DATE` and the load script does not set it, so the five customers appear as signed up on 2024-11-23, the day the rows were inserted into the course database, while the purchases run from 11-18 to 11-21. The PostgreSQL test confirms it: the signup date is always the load date.
- The "top 5 products with revenue above 130" query has no `LIMIT`; after the cut three products are left (notebook, monitor and smartphone). The final `DROP TABLE IF EXISTS dbadmin.resultado` drops nothing, because `resultado` was a Python variable name and the saved table is `dsa_vendas_por_produto`.
- The categories CSV ships with the material and is already in the course catalog, but the notebook never uses it. By category, electronics add up to R$ 450 with two products, peripherals to R$ 400 with three (monitor, mouse and keyboard) and books to R$ 50.

![Revenue by product, colored by category, with the course's R$ 130 cut](figures/revenue_by_product.png)

## What ran where

| step | in the course | here |
|---|---|---|
| source database | `docker run` of `postgres` on port 5435 | [source/docker-compose.yml](source/docker-compose.yml) with the same container; locally a portable PostgreSQL 17 on 5435; in CI a `postgres:17` service |
| source load | SQL pasted into pgAdmin | [sql/01_schema.sql](sql/01_schema.sql) and [sql/02_seed.sql](sql/02_seed.sql), same rows |
| replication | Airbyte, PostgreSQL source and Databricks destination | does not run here; its result is in `data/landed/`, taken from the exported notebook outputs |
| transformation | notebook in Databricks | [pipeline.py](pipeline.py), run with local Spark on the snapshot or reading the source over JDBC |
| write | `saveAsTable` into `dsa_work_env.dbadmin` | `save_tables`, tested in CI (Spark on Windows cannot write without winutils) |

The course notebook itself is not in the repository, since it is part of the course material. [databricks/pipeline_job.py](databricks/pipeline_job.py) is the Databricks version that calls the functions in `pipeline.py`, in notebook source format; it has not been run there.

## Airbyte setup

How I would set up the connection, for anyone reproducing it with a local Airbyte (`abctl local install`):

- PostgreSQL source: host `host.docker.internal` (Airbyte runs in a container and the database is on the host), port 5435, database `postgresDSADB`, schema `dbadmin`, user `dbadmin`. Without CDC, change detection is by cursor or xmin; with two small tables, full refresh is enough.
- Databricks destination: hostname and HTTP path of a SQL warehouse, catalog `dsa_work_env`, schema `dbadmin` and an access token.
- Sync mode: full refresh with overwrite. In append mode every sync adds the whole table again; the pipeline's `latest_per_key` keeps the latest row per key, and one test doubles the sales and checks that revenue does not change.

## Files

| file | contents |
|---|---|
| [pipeline.py](pipeline.py) | reading (snapshot, categories CSV, PostgreSQL over JDBC), cleaning, integrity checks, reports and writes |
| [run_pipeline.py](run_pipeline.py) | the pipeline from the command line, with a `landed` or `postgres` source |
| [test_pipeline.py](test_pipeline.py) | 14 tests: 10 with local Spark, 1 that saves tables (CI only) and 3 against the PostgreSQL at `PIPELINE_DSN` |
| [data/landed/](data/landed) | `dsa_clientes.csv` and `dsa_vendas.csv` as Airbyte wrote them to Databricks |
| [data/product_categories.csv](data/product_categories.csv) | categories of the six products (chapter 20 material) |
| [output/](output) | the reports as CSV |

```
python -m pytest case-studies/databricks-pipeline
python case-studies/databricks-pipeline/run_pipeline.py
python case-studies/databricks-pipeline/run_pipeline.py --source postgres
```

`PIPELINE_DSN` is a libpq connection string; the default points to `localhost:5435` with the course's example user and password. The PostgreSQL tests recreate the `dbadmin` schema on every run and are skipped when there is no database. The JDBC driver comes from Maven (`org.postgresql:postgresql:42.7.4`); on Windows the first run with `--source postgres` only downloads the jar and fails, and from the second run on the jar goes straight onto the driver classpath.
