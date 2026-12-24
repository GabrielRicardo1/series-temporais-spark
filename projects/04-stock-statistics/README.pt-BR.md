# Projeto 4: testes estatísticos em preços de ações

[English](README.md) · **Português**

Capítulo 12 do curso. Três scripts baixam dez anos de cotações da Microsoft e da Apple no Yahoo Finance (30/06/2013 a 30/06/2023), carregam no Spark e aplicam uma série de testes na coluna `Close`: Shapiro-Wilk, Anderson-Darling e Levene (script 1), ADF, KPSS, Phillips-Perron e Ljung-Box (script 2) e causalidade de Granger entre as duas ações (script 3).

Refiz os três scripts na mesma janela e depois fiz a cada teste a pergunta que ele consegue responder. No preço quase tudo rejeita, por um motivo só: a série tem tendência e raiz unitária. No retorno diário (log) os mesmos testes descrevem coisas que importam para risco: caudas pesadas, volatilidade que vem em blocos e nenhuma relação estável de precedência entre as duas ações quando o mercado entra na conta. O último notebook roda a bateria inteira nas 30 ações do Dow Jones com Spark, que é onde o Spark tem papel de verdade neste projeto.

![p-valor do teste de Granger, Microsoft para Apple, em quatro versões do teste](figures/granger_specs.png)

## Resultados

| teste | no preço (curso) | no retorno diário (log) |
|---|---|---|
| Shapiro-Wilk, Anderson-Darling, Jarque-Bera | rejeitam, por causa da tendência | rejeitam: curtose em excesso de 8,7, 17 dias além de 4 desvios-padrão onde a normal espera 0,16 |
| Levene | as metades diferem porque o preço subiu | volatilidade anual vai de 15% (2017) a 44% (2020), p perto de 1e-37 |
| ADF, Phillips-Perron, KPSS | raiz unitária, também no log do preço com tendência | estacionário |
| Ljung-Box | Q = 98 mil, o preço de hoje parece o de ontem | autocorrelação de -0,13 na 1a defasagem, quase toda de março de 2020 (-0,03 sem 2020) |
| Ljung-Box no quadrado, ARCH-LM | | volatilidade agrupada; some no resíduo padronizado de um GARCH(1,1) com erros t |
| Granger, MSFT para AAPL, 1 defasagem | p < 0,001 | p = 0,0015 com o F comum, 0,025 com erros robustos HC3, 0,48 com o SPY como controle |

O Granger do curso, no preço, aponta causalidade nos dois sentidos. Com raiz unitária e sem cointegração (Engle-Granger p = 0,31) a estatística não segue a distribuição F, e esses p-valores não informam nada. No retorno, o que sobra enfraquece com erros robustos à heterocedasticidade e some na primeira defasagem quando o ETF do S&P 500 entra na regressão. O próprio SPY "causa" as duas ações no sentido de Granger, o que só reflete a autocorrelação negativa dele durante a queda de 2020.

Como Granger é uma pergunta sobre previsão, também fiz a previsão. Reestimando todo dia a partir de julho de 2020 (754 previsões de um dia do retorno da Apple), acrescentar o retorno de ontem da Microsoft aumenta o RMSE de 1,970% (prever zero) para 1,984%, e o Diebold-Mariano não acha nenhum modelo diferente da previsão ingênua.

No Dow 30, as 31 séries rejeitam normalidade e têm volatilidade agrupada. Dos 870 pares ordenados, 203 testes de Granger dão p < 0,05, quando o acaso daria uns 43; com o SPY como controle, 98. Depois do Benjamini-Hochberg com taxa de falsas descobertas de 5%, sobra um par.

## Arquivos

| arquivo | conteúdo |
|---|---|
| [01_prices_and_normality.ipynb](01_prices_and_normality.ipynb) | script 1: sumário no Spark, normalidade e Levene no preço e no retorno, caudas e VaR |
| [02_stationarity_and_autocorrelation.ipynb](02_stationarity_and_autocorrelation.ipynb) | script 2: ADF, KPSS, PP e Ljung-Box, ARCH-LM e GARCH(1,1) |
| [03_granger.ipynb](03_granger.ipynb) | script 3: Granger no preço e no retorno, erros robustos, controle de mercado, ano a ano, backtest fora da amostra |
| [04_dow30_spark.ipynb](04_dow30_spark.ipynb) | a bateria para 31 séries com `applyInPandas` e 870 pares de Granger com `mapInPandas` |
| [stock_stats.py](stock_stats.py) | carga, os testes do curso, a bateria no retorno, Granger com controles e erros robustos, funções do Spark |
| [jobs/dow_tests.py](jobs/dow_tests.py) | o notebook 4 como job para `spark-submit` |
| [data/](data) | retrato do Yahoo Finance: `close.csv` (a coluna do curso) e `adj_close.csv` (Dow 30 e SPY, ajustados por dividendos) |
| [test_stock_stats.py](test_stock_stats.py) | 16 testes: a função de Granger contra o statsmodels, precedência plantada e fator comum, previsor sem olhar o futuro, Spark contra pandas |

## Como rodar

Da raiz do repositório, com o `requirements.txt` da raiz instalado:

```
python -m pytest projects/04-stock-statistics
python projects/04-stock-statistics/jobs/dow_tests.py          # local[*]
```

No cluster do capítulo 8 ([cluster/](../../cluster)):

```
docker exec spark-master spark-submit projects/04-stock-statistics/jobs/dow_tests.py --out /opt/spark/output/04-stock-statistics
```

Os notebooks e o job rodaram em `local[*]` no Windows. O job junta os resultados no driver e grava os CSVs com pandas, sem gravação pelo Hadoop. `stock_stats.refresh_snapshot()` baixa os dados de novo; os testes e o CI leem só os CSVs.

Dados do Yahoo Finance via `yfinance`, só para estudo.
