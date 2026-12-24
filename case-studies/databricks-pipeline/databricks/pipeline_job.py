# Databricks notebook source
# MAGIC %md
# MAGIC # Pipeline de vendas no Databricks
# MAGIC
# MAGIC Versão do notebook do curso que usa as funções de `pipeline.py`. As tabelas `dsa_clientes` e `dsa_vendas`
# MAGIC chegam pelo Airbyte em `dsa_work_env.dbadmin`; `dsa_produtos_categorias` é o CSV do capítulo 20 carregado
# MAGIC como tabela. Escrito para rodar num Git folder com o repositório inteiro; não foi executado no Databricks.

# COMMAND ----------

import sys
from pathlib import Path

from pyspark.sql import functions as F

# In a Git folder the notebook directory is the working directory; pipeline.py is one level up.
sys.path.insert(0, str(Path.cwd().parent))

import pipeline as pl

# COMMAND ----------

CATALOG, SCHEMA = "dsa_work_env", "dbadmin"
spark.sql(f"USE CATALOG {CATALOG}")
spark.sql(f"USE {SCHEMA}")

customers_raw = spark.table("dsa_clientes")
sales_raw = spark.table("dsa_vendas")
categories = spark.table("dsa_produtos_categorias")

# COMMAND ----------

# MAGIC %md
# MAGIC Quando cada sincronização do Airbyte gravou cada tabela.

# COMMAND ----------

display(pl.sync_info(customers_raw).withColumn("tabela", F.lit("dsa_clientes"))
        .unionByName(pl.sync_info(sales_raw).withColumn("tabela", F.lit("dsa_vendas"))))

# COMMAND ----------

tables = pl.build(customers_raw, sales_raw, categories)
checks = pl.integrity(tables["clientes_tratados"], tables["vendas_tratadas"], categories)
print(checks)
assert checks["duplicate_sale_ids"] == 0 and checks["sales_without_customer"] == 0, checks

# COMMAND ----------

display(tables["resumo_vendas"])

# COMMAND ----------

display(tables["vendas_por_produto"])

# COMMAND ----------

display(tables["vendas_por_categoria"])

# COMMAND ----------

pl.save_tables(tables, f"{CATALOG}.{SCHEMA}")
