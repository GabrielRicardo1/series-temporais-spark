# Previsão de vendas mensais com PySpark

[English](README.md) · **Português**

Projeto 2 do curso (capítulo 9). O curso entrega três scripts: um job Spark que ajusta uma regressão linear do MLlib com o ano e o número do mês, avalia num `randomSplit` 70/30 e salva o `PipelineModel`; um job de deploy que carrega o modelo e prevê jan a jun/2025; e um script em pandas que desenha esses seis pontos. A base é uma série mensal de vendas de jan/2013 a dez/2024.

Mantive o pipeline do Spark ML e a separação entre treino e deploy, troquei as variáveis e a avaliação e depois repeti a comparação em vendas de verdade: a Pesquisa Mensal de Comércio (PMC) do IBGE, volume de vendas do varejo brasileiro desde 2000.

Notebooks: [1. o modelo do curso](01_course_model.ipynb) · [2. vendas do varejo brasileiro](02_retail_sales.ipynb)

## Base do curso

As "vendas" são de novo a AirPassengers, a mesma série da parte mensal do [projeto 1](../01-active-users), aqui só com os três primeiros meses alterados em uma ou duas unidades.

Com `randomSplit` o modelo do curso tem R² entre 0,75 e 0,88 conforme a semente (RMSE de 35 a 56). Os meses de teste ficam entre meses de treino, então o coeficiente do ano é estimado já com 2022 a 2024 dentro do treino. Treinado até 2021 e testado em 2022 a 2024, o mesmo modelo fica com RMSE 71 e R² 0,18.

O mês entra como número de 1 a 12, então o modelo linear tem uma inclinação só para ele: cada mês vende 2,2 unidades a mais que o anterior e o pico do ano tem que cair em dezembro. A série tem pico em julho e agosto. O substituto continua sendo uma `LinearRegression` do MLlib, num pipeline com o mês em one-hot (`OneHotEncoder`, dezembro como base), tendência linear, log das vendas como alvo e um `SQLTransformer` no fim que devolve `exp(prediction)`, para o modelo salvo prever em vendas. Ele é ajustado nos últimos 84 meses; a janela foi escolhida com as origens de dez/2016 a nov/2019 e avaliada depois.

Backtest de 1 a 6 meses à frente, uma origem por mês de dez/2019 a jun/2024 (55 origens):

| modelo | MAE | MASE |
|---|---|---|
| log, tendência e mês, 84 meses | 17,0 | 0,64 |
| ingênua sazonal | 38,2 | 1,44 |
| modelo do curso (ano e mês como números) | 52,2 | 1,96 |
| ingênua | 72,4 | 2,72 |

O modelo do curso perde para a ingênua sazonal, que só repete o mesmo mês do ano anterior. O pipeline novo erra 56% menos que ela. Os erros dele pendem para cima (o crescimento desacelera nos últimos anos e a tendência linear no log segue o ritmo antigo), então o intervalo de 80% para 2025, tirado dos erros do backtest, fica quase todo abaixo da previsão.

![Jan a jun/2025: modelo do curso, pipeline novo e intervalo](figures/forecast_2025.png)

## Vendas reais do varejo

Índice de volume da PMC (IBGE, tabela 8880 do SIDRA, 2022 = 100, sem ajuste sazonal), de jan/2000 a out/2026, guardado em `data/` em 24/12/2026 porque o IBGE revisa os meses recentes. O volume cresceu 5,2% ao ano de 2000 a 2013 e 0,7% ao ano de 2013 a 2025, com a recessão de 2014 a 2016 tirando 10% do nível. Dezembro fica 31% acima da média do ano.

Mesmos modelos, mesmo backtest. A janela é escolhida com as origens de dez/2007 a nov/2014 e avaliada de dez/2014 a abr/2026 (137 origens):

| modelo | MAE, escolha (2008-2014) | MAE, avaliação (2015-2026) |
|---|---|---|
| log, tendência e mês, 36 meses | 2,14 | 3,65 |
| ingênua sazonal | 5,23 | 3,54 |
| modelo do curso | 7,48 | 11,03 |
| log, tendência e mês, histórico todo | 6,25 | 16,86 |

Até 2014 a regressão tinha menos da metade do erro da ingênua sazonal. Depois a vantagem some: 3% mais erro, mais perto do real em 49% das previsões, e a ordem se mantém sem 2020 e 2021. Ela perde nos anos em que a tendência vira. Em 2015 ainda projeta a alta de 2012 a 2014 enquanto as vendas caem; em 2017 projeta a queda da recessão enquanto as vendas se recuperam. A ingênua sazonal supõe crescimento zero e é justamente aí que ela chega mais perto.

![MAE por ano do mês previsto, ingênua sazonal e regressão de 36 meses](figures/retail_error_by_year.png)

A janela de 24 meses é a melhor na avaliação (10% abaixo da ingênua sazonal), mas ficou em segundo no período de escolha, e trocar agora seria escolher pelo teste.

## Spark

- `sales.seasonal_pipeline()` e `sales.course_pipeline()` são os pipelines do MLlib; [`jobs/train.py`](jobs/train.py) e [`jobs/deploy.py`](jobs/deploy.py) são os dois jobs do curso reescritos em volta deles, e rodam com `spark-submit` ou com `python`.
- O backtest reajusta cada modelo em cada origem: 910 ajustes na base do curso e 2.210 na PMC. `sales.spark_backtest` transforma cada par (origem, modelo) numa linha e roda tudo com `groupBy().applyInPandas()`, um reajuste por tarefa de worker Python, o mesmo desenho de quem ajusta um modelo por loja ou produto. Dentro da tarefa a regressão é resolvida em numpy, porque aqui cada ajuste do MLlib custa uns 4 segundos de overhead de job. Os testes conferem que a versão numpy dá as mesmas previsões do pipeline do MLlib e que `spark_backtest` devolve a mesma tabela do `tslib.validation.backtest`.

O que rodou onde: os notebooks e todos os testes menos um rodaram local no Windows com `local[*]` (PySpark 4.3, Java 21). Salvar o `PipelineModel` passa pelas APIs de arquivo do Hadoop, que no Windows precisam do `winutils.exe`, então o par treino e deploy é um teste `writes` que roda só no CI, em Linux; nos notebooks o modelo é ajustado e usado na mesma sessão.

## Arquivos

| arquivo | conteúdo |
|---|---|
| [sales.py](sales.py) | leitura dos dados (CSV do curso, PMC do SIDRA), colunas de calendário em pandas e Spark, os dois pipelines do MLlib, as versões em numpy, o backtest no Spark, intervalos |
| [jobs/train.py](jobs/train.py) | avalia os últimos 12 meses, reajusta com tudo e salva o pipeline |
| [jobs/deploy.py](jobs/deploy.py) | carrega o pipeline e grava a previsão dos próximos meses em CSV |
| [test_sales.py](test_sales.py) | 13 testes, sem rede; 4 sobem uma sessão Spark local e 1 também grava |
| [data/](data) | `sales.csv` (arquivo do curso), `pmc_retail_volume.csv` (cópia da PMC) |
| [output/](output) | backtests salvos, as 20 divisões aleatórias do curso, previsões para 2025 e para nov/2026 a abr/2027 |
| [figures/](figures) | gráficos usados aqui e nos notebooks |

```
python -m pytest projects/02-sales-forecast
python projects/02-sales-forecast/jobs/train.py --model model     # no Windows precisa do winutils.exe
python projects/02-sales-forecast/jobs/deploy.py --model model --months 6
```
