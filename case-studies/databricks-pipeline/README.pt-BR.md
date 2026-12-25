# Pipeline PostgreSQL, Airbyte e Databricks

[English](README.md) · **Português**

Primeira parte do projeto completo com Databricks, capítulos 19 e 20 do curso. Um PostgreSQL faz o papel de sistema de origem, com uma tabela de clientes e uma de vendas. O Airbyte copia as duas para o Databricks, e um notebook lá dentro calcula o faturamento por produto e grava o resultado como tabela no catálogo `dsa_work_env`. A segunda parte do projeto não está no repositório.

```mermaid
flowchart LR
    pg[(PostgreSQL<br/>dbadmin.dsa_clientes<br/>dbadmin.dsa_vendas)] -->|Airbyte| raw[Databricks<br/>dsa_work_env.dbadmin<br/>tabelas como chegaram]
    csv[product_categories.csv] --> raw
    raw -->|pipeline.py| out[vendas tratadas<br/>faturamento por produto<br/>e por categoria]
```

Não usei conta no Databricks nem instalei o Airbyte. O notebook do curso foi exportado com as saídas, e duas delas mostram as tabelas inteiras como o Airbyte as deixou no Databricks, com as colunas de controle e os tipos. Salvei essas saídas em [data/landed/](data/landed) e escrevi as transformações em PySpark puro, para rodar igual lá e aqui. A origem roda num PostgreSQL local e no CI.

Notebook: [01_pipeline.ipynb](01_pipeline.ipynb)

## O que saiu

- O Airbyte grava `valor_total`, que é `NUMERIC(10,2)` na origem, como `decimal(38,10)`. A soma por produto herda `decimal(38,10)`, a média sai `decimal(38,14)`, e o curso acaba convertendo para `float` para a tabela ficar legível. O pipeline devolve a coluna a `decimal(10,2)` na limpeza e as somas ficam em `decimal(12,2)`.
- As duas tabelas vieram de sincronizações diferentes: vendas às 22:02 (sincronização 1) e clientes às 22:33 (sincronização 2, geração 1). Na origem a chave estrangeira garante que toda venda tem cliente; no Databricks nada garante isso, ainda mais com cópias feitas em momentos diferentes. `integrity()` confere vendas sem cliente, chaves repetidas e produtos sem categoria antes dos relatórios.
- Todas as seis vendas são anteriores ao cadastro do cliente. `data_cadastro` tem `DEFAULT CURRENT_DATE` e a carga não informa a data, então os cinco clientes aparecem cadastrados em 23/11/2024, o dia em que as linhas foram inseridas no banco do curso, e as compras são de 18 a 21/11. O teste no PostgreSQL confirma: a data de cadastro é sempre a data da carga.
- A consulta "top 5 produtos com receita acima de 130" não tem `LIMIT`; com o corte sobram três produtos (notebook, monitor e smartphone). O `DROP TABLE IF EXISTS dbadmin.resultado` do fim não apaga nada, porque `resultado` era o nome de uma variável Python e a tabela gravada se chama `dsa_vendas_por_produto`.
- O CSV de categorias vem no material e já está no catálogo do curso, mas o notebook não usa. Por categoria, eletrônicos somam R$ 450 com dois produtos, periféricos R$ 400 com três (monitor, mouse e teclado) e livros R$ 50.

![Faturamento por produto, colorido por categoria, com o corte de R$ 130 do curso](figures/revenue_by_product.png)

## O que rodou onde

| etapa | no curso | aqui |
|---|---|---|
| banco de origem | `docker run` do `postgres` na porta 5435 | [source/docker-compose.yml](source/docker-compose.yml) com o mesmo container; localmente um PostgreSQL 17 portátil na 5435; no CI um serviço `postgres:17` |
| carga da origem | SQL colado no pgAdmin | [sql/01_schema.sql](sql/01_schema.sql) e [sql/02_seed.sql](sql/02_seed.sql), com as mesmas linhas |
| replicação | Airbyte, origem PostgreSQL e destino Databricks | não roda aqui; o resultado dele está em `data/landed/`, tirado das saídas do notebook exportado |
| transformação | notebook no Databricks | [pipeline.py](pipeline.py), rodado com Spark local sobre o snapshot ou lendo a origem por JDBC |
| gravação | `saveAsTable` em `dsa_work_env.dbadmin` | `save_tables`, testado no CI (o Spark no Windows não grava sem winutils) |

O notebook do curso não está no repositório, porque faz parte do material do curso. [databricks/pipeline_job.py](databricks/pipeline_job.py) é a versão para o Databricks que chama as funções de `pipeline.py`, no formato de notebook-fonte; não foi executada lá.

## Configuração do Airbyte

Como eu montaria a conexão, para quem for reproduzir com o Airbyte local (`abctl local install`):

- Origem PostgreSQL: host `host.docker.internal` (o Airbyte roda em container e o banco está na máquina), porta 5435, banco `postgresDSADB`, schema `dbadmin`, usuário `dbadmin`. Sem CDC, a detecção de mudanças fica por cursor ou xmin; com duas tabelas pequenas, refresh completo resolve.
- Destino Databricks: hostname e HTTP path de um SQL warehouse, catálogo `dsa_work_env`, schema `dbadmin` e um token de acesso.
- Modo de sincronização: full refresh com overwrite. Em append, cada sincronização acrescenta a tabela inteira de novo; o `latest_per_key` do pipeline fica com a linha mais recente de cada chave, e há um teste que dobra as vendas e confere que o faturamento não muda.

## Arquivos

| arquivo | conteúdo |
|---|---|
| [pipeline.py](pipeline.py) | leitura (snapshot, CSV de categorias, PostgreSQL por JDBC), limpeza, conferências de integridade, relatórios e gravação |
| [run_pipeline.py](run_pipeline.py) | o pipeline pela linha de comando, com origem `landed` ou `postgres` |
| [test_pipeline.py](test_pipeline.py) | 14 testes: 10 com Spark local, 1 que grava tabelas (só no CI) e 3 contra o PostgreSQL de `PIPELINE_DSN` |
| [data/landed/](data/landed) | `dsa_clientes.csv` e `dsa_vendas.csv` como o Airbyte gravou no Databricks |
| [data/product_categories.csv](data/product_categories.csv) | categorias dos seis produtos (material do capítulo 20) |
| [output/](output) | os relatórios em CSV |

```
python -m pytest case-studies/databricks-pipeline
python case-studies/databricks-pipeline/run_pipeline.py
python case-studies/databricks-pipeline/run_pipeline.py --source postgres
```

`PIPELINE_DSN` é uma string de conexão libpq; o padrão aponta para `localhost:5435` com o usuário e a senha de exemplo do curso. Os testes contra o PostgreSQL recriam o schema `dbadmin` a cada execução e são pulados se não houver banco. O driver JDBC vem do Maven (`org.postgresql:postgresql:42.7.4`); no Windows a primeira execução com `--source postgres` só baixa o jar e falha, e da segunda em diante o jar entra direto no classpath do driver.
