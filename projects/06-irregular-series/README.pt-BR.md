# Preço de imóveis vendidos em datas irregulares

[English](README.md) · **Português**

Projeto 6 do curso, capítulo 14. A base tem 32.440 vendas de imóveis (data, preço, casa ou apartamento, número de quartos) em datas quaisquer, de fevereiro de 2011 a julho de 2024. O curso transforma a série em mensal tirando a média do log do preço, descarta o tipo de imóvel, arredonda a média de quartos, usa ano e mês como atributos de uma regressão linear, avalia o MAE nos últimos 20% dos meses e prevê agosto de 2024 para "um imóvel de 4 quartos". O desafio do capítulo é converter tudo para PySpark e rodar no cluster.

Reproduzi os números do curso (MAE de 0,0577 em log, previsão de 727.728,53) em pandas e em Spark, conferi os dados e cada passo, e troquei a média simples por um índice por tipo de imóvel ajustado pela mistura de vendas, que é como índices de preço de imóveis tratam vendas irregulares.

Notebooks: [1. o pipeline do curso](01_course_pipeline.ipynb) · [2. índice por tipo de imóvel](02_mix_adjusted_index.ipynb) · [3. PySpark e o job](03_pyspark.ipynb)

## O que saiu

- O último ano do arquivo é cópia do anterior. De 27/07/2023 em diante, 2.859 das 2.863 vendas repetem uma venda do mesmo dia um ano antes, com o mesmo preço, tipo e quartos (de 1 a 26/07/2023 são 2 de 247). Por isso não há venda em 29/02/2024, e 12 dos 33 meses de teste do curso são essa repetição. Reproduzo o curso com o arquivo inteiro e avalio tudo com as 29.577 vendas reais, até 26/07/2023.
- O ADF do curso ("as duas séries são estacionárias") foi rodado nas colunas na ordem das linhas do arquivo, que tem as casas primeiro e os apartamentos depois, sem intervalo fixo entre uma linha e outra. Na média mensal, a série que o curso modela, o ADF não rejeita a raiz unitária e o KPSS rejeita a estacionariedade.
- Casas e apartamentos são dois mercados. De 2013 a 2022 a casa de 3 quartos subiu 40% e o apartamento de 2 quartos 13%, quase tudo entre 2013 e 2014; de 2014 a 2022 ele ficou parado. Ao mesmo tempo a fatia de apartamentos nas vendas passou de 12% para 26%. A média do curso sobe 28% no período; uma cesta fixa de imóveis, 36%.
- Depois do arredondamento a coluna de quartos vale 3 em 156 dos 162 meses. O coeficiente sai dos outros 6 (dois deles com 2 e 3 vendas), e o "4 quartos" da previsão final quer dizer "um mês em que a média arredondada deu 4". Com 3, a mesma previsão cai 70 mil.
- Na série mensal, em 16 origens com 12 meses à frente, a regressão do curso, a média dos últimos 12 meses e a ingênua sazonal empatam em volta de 0,039 de MAE em log. No corte único do curso a regressão perde para as três, porque estende uma tendência que parou em 2022. No índice de apartamentos ela erra o dobro da média recente.
- Venda a venda (6.160 vendas de novembro de 2021 a julho de 2023, com dados até outubro de 2021), a regressão do curso erra 19,4% na mediana; a mediana recente do mesmo tipo e número de quartos erra 14,2%, e o índice com efeito de quartos 15,1%. Nos apartamentos de 2 e de 1 quarto o erro do curso fica em 40% e 55%. Sem localização e área na base, uns 14% parece ser o piso.
- Previsão até julho de 2025: índice de cada tipo parado na média dos últimos 12 meses, com faixa de 10% a 90% tirada de um backtest de 24 meses. Uma casa de 4 quartos sai por uns 770 mil, e uma venda isolada desse segmento cai entre uns 590 mil e 1,1 milhão em 80% dos casos.
- Em Spark, o pipeline do curso (`VectorAssembler`, `StandardScaler`, `LinearRegression`) dá o mesmo MAE e a mesma previsão, e o índice por tipo, com `StringIndexer` e `OneHotEncoder` e equações normais, bate com o numpy até 1e-13.

![Índice por tipo de imóvel e a média do curso contra uma cesta fixa](figures/index_by_kind.png)

![Erro mediano por venda, por tipo e número de quartos](figures/sale_errors.png)

## Arquivos

| arquivo | conteúdo |
|---|---|
| [irregular_sales.py](irregular_sales.py) | leitura, checagem da cópia, o pipeline do curso, índice por tipo, backtest mensal, previsão por venda e as versões em Spark |
| [jobs/train.py](jobs/train.py) | pipeline do curso e índice treinados com Spark ML, para `spark-submit` |
| [test_irregular_sales.py](test_irregular_sales.py) | 13 testes: números do curso, cópia do último ano, índice recuperando valores plantados, backtest sem olhar o futuro, Spark contra pandas e numpy, o job |
| [data/sales.csv](data/sales.csv) | o arquivo do curso, sem mudança |
| [output/](output) | tabelas dos backtests, erros por venda, previsões e as saídas do job |
| [figures/](figures) | gráficos usados aqui e nos notebooks |

## Como rodar

Da raiz do repositório, com o `requirements.txt` da raiz instalado:

```
python -m pytest projects/06-irregular-series
python projects/06-irregular-series/jobs/train.py          # local[*]
```

No cluster do capítulo 8 ([cluster/](../../cluster)):

```
spark-submit --master spark://127.0.0.1:7077 projects/06-irregular-series/jobs/train.py
docker exec spark-master spark-submit projects/06-irregular-series/jobs/train.py --out /opt/spark/output/06-irregular-series
```

Os notebooks e os testes rodaram em `local[*]` no Windows. O job também rodou no cluster nativo do Windows do capítulo 8 (master e dois workers de 2 núcleos em 127.0.0.1), em 65 s, com os mesmos números e o mesmo índice do modo local. O compose do Docker não roda nesta máquina e é testado só no CI. Salvar o pipeline com `--model-dir` grava pelo Hadoop, que no Windows precisa do `winutils.exe`; esse teste é pulado aqui e roda no CI.
