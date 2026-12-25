# Séries temporais e real-time analytics com Spark

[English](README.md) · **Português**

Projetos do curso Modelagem de Séries Temporais e Real-Time Analytics com Apache Spark e Databricks, um dos seis da Formação Cientista de Dados 4.0 da Data Science Academy. Estão aqui sete dos dez projetos do curso, com o cluster do capítulo 8 e a primeira parte do estudo de caso com Databricks; os projetos 3, 7 e 10 e a segunda parte do estudo de caso ficaram de fora.

Todo modelo é comparado com a previsão ingênua e a ingênua sazonal e avaliado só em dados posteriores à origem da previsão (janela expansiva, nunca sorteando linhas). O que é comum a todos os projetos fica em [`tslib`](tslib): métricas (MAE, RMSE, sMAPE, MASE), referências e o laço de backtest. Quando a base do curso é sintética ou pouco clara, o projeto roda também em dados públicos (consumo de energia da EPE, pesquisas de varejo e de safras do IBGE, cotações do Yahoo Finance, acessos da Wikimedia, sensores do NAB e clima da NASA POWER e do Open-Meteo). O texto dos notebooks e os gráficos estão em português; código, nomes de arquivo e comentários, em inglês.

## Projetos

| # | projeto | técnicas | o que saiu dele |
|---|---|---|---|
| 01 | [Usuários ativos em um site](projects/01-active-users) | decomposição, ADF e KPSS, log, Box-Cox e diferenciação, suavização exponencial, ARIMA, SARIMAX, backtest semanal com janela expansiva, regressão de hora da semana | Em 13 origens semanais, um modelo de hora da semana com tendência tem MAE de 67 contra 85 da ingênua sazonal semanal e 139 do SARIMAX do curso, e também ganha nas visualizações horárias da Wikipédia (MAE 14% menor) |
| 02 | [Previsão de vendas mensais com PySpark](projects/02-sales-forecast) | pipeline do Spark ML (OneHotEncoder, LinearRegression, SQLTransformer), jobs de treino e deploy, backtest distribuído com applyInPandas, PMC do IBGE | Nas vendas reais do varejo, uma regressão com log, tendência e mês vence até 2014 e empata com a ingênua sazonal de 2015 a 2026; na série do curso, erra 56% menos que a ingênua sazonal |
| 04 | [Testes estatísticos em preços de ações](projects/04-stock-statistics) | normalidade, Levene, ADF/KPSS/Phillips-Perron, Ljung-Box, ARCH-LM, GARCH(1,1), Granger com erros robustos e controle de mercado, Benjamini-Hochberg, `applyInPandas`/`mapInPandas` no Dow 30 | Dos 870 pares do Dow 30, um sobrevive a FDR de 5%. A causalidade de Granger de MSFT para AAPL (p < 0,001 no preço) some no retorno quando o SPY entra como controle (p = 0,48) e não melhora a previsão fora da amostra |
| 05 | [Demanda mensal de energia na indústria de alimentos](projects/05-energy-demand) | identificação da ordem pela ACF e PACF, ADF e KPSS, busca pelo AIC com auto_arima, SARIMAX com temperatura, Holt-Winters amortecido, backtest com janela crescente, cobertura do intervalo, backtest por estado com groupBy e applyInPandas | No consumo mensal de energia da indústria de alimentos da EPE, o SARIMA(0,1,1)(0,1,1) lido na ACF erra 4,3% ao mês em São Paulo contra 5,4% da ingênua sazonal, o auto_arima refeito a cada origem erra 4,8%, e a temperatura não muda nada nem quando o valor futuro é conhecido. Nos 22 estados no Spark, pesando pelo consumo: 4,2% contra 5,4% |
| 06 | [Preço de imóveis em datas irregulares](projects/06-irregular-series) | série irregular agregada por mês, ADF e KPSS, regressão hedônica com dummies de tempo, índice por tipo de imóvel e cesta fixa, backtest com janela expansiva, previsão por venda, `Pipeline` do Spark ML com `StringIndexer`, `OneHotEncoder` e equações normais | De 2013 a 2022 as casas subiram 40% e os apartamentos 13%, e como a fatia de apartamentos dobrou uma média mensal simples sobe 28% onde uma cesta fixa sobe 36%; venda a venda, a mediana recente do mesmo tipo e número de quartos erra 14,2% na mediana contra 19,4% da regressão do curso |
| 08 | [Anomalias em sensores IoT em tempo real](projects/08-iot-anomaly) | VectorAssembler e StandardScaler no Spark, autoencoder LSTM no TensorFlow, erro de reconstrução, Structured Streaming de socket com foreachBatch, janelas deslizantes, avaliação por evento em falhas rotuladas (NAB) | Numa série real de temperatura de máquina com 4 falhas rotuladas, treinando com a primeira semana, um limite inferior tirado dessa semana pega as 4 com 5 alarmes falsos; a rede com janelas de 3 horas pega as 4 com 30 a 44 alarmes falsos em dez semanas, e o pipeline do curso pega 2 |
| 09 | [Crescimento de culturas com PySpark e LLM](projects/09-crop-growth) | regressão no Spark ML, teste de permutação rodado no Spark, remoção de tendência e backtest com applyInPandas, rendimento municipal do IBGE com clima da NASA POWER, LLM aberto (Qwen2.5) dentro de tarefas do mapInPandas, checagem de números do texto gerado | Nos rendimentos reais, a chuva de dezembro a fevereiro move a soja gaúcha em 18% por mm/dia, e somada à tendência reduz o erro da estimativa estadual durante a safra de 28% para 17% (2013 a 2024). O Qwen2.5-0.5B errou o sentido de algum número em 17 das 18 notas; a checagem pegou 4 |

![Uma semana da validação: observado, SARIMAX do curso, ingênua sazonal semanal e o modelo de hora da semana, projeto 1](projects/01-active-users/figures/validation_week.png)

![Janeiro a junho de 2025: modelo do curso, novo pipeline e intervalo, projeto 2](projects/02-sales-forecast/figures/forecast_2025.png)

![p-valor do teste de Granger, Microsoft para Apple, em quatro versões do teste, projeto 4](projects/04-stock-statistics/figures/granger_specs.png)

![Erro por horizonte em São Paulo: ingênua sazonal, Holt-Winters, SARIMA de ordem fixa e SARIMA do auto_arima, projeto 5](projects/05-energy-demand/figures/backtest_horizon_sp.png)

![Índice por tipo de imóvel e a média do curso contra uma cesta fixa, projeto 6](projects/06-irregular-series/figures/index_by_kind.png)

![Alarmes de cada detector ao longo da série de temperatura da máquina, projeto 8](projects/08-iot-anomaly/figures/machine_alarms.png)

![Chuva de verão contra o rendimento da soja gaúcha, projeto 9](projects/09-crop-growth/figures/rain_vs_soy.png)

## Estudos de caso

| # | estudo de caso | técnicas | o que saiu dele |
|---|---|---|---|
| 1 | [Pipeline PostgreSQL, Airbyte e Databricks](case-studies/databricks-pipeline) (parte 1; as etapas do Airbyte e do Databricks não rodaram aqui, o resultado delas vem do notebook exportado do curso) | origem PostgreSQL (Docker, SQL), replicação com Airbyte para o Databricks, PySpark sobre as tabelas replicadas, metadados do Airbyte e deduplicação no modo append, JDBC, conferências de integridade, saveAsTable | O pipeline devolve os tipos da origem, já que o Airbyte grava NUMERIC(10,2) como decimal(38,10), e confere a integridade referencial que o lakehouse não garante (as duas tabelas vieram de sincronizações com 31 minutos de diferença). As seis vendas são anteriores ao cadastro do cliente, porque data_cadastro assume a data da carga |

## Notas sobre o material

Pontos sobre os dados e o código do curso, detalhados no README de cada projeto.

- 01: as duas bases são séries de prática conhecidas, com outras datas. O RMSE em log é comparado com o RMSE em usuários; na mesma escala o ARIMA empata com a ingênua e a ingênua sazonal de 24 horas ganha dos cinco modelos.
- 02: a série é de novo a AirPassengers. O modelo original tem R² de 0,75 a 0,88 (mediana 0,84) com randomSplit e 0,18 com corte no tempo.
- 04: o teste de Granger roda nos preços.
- 05: os arquivos são ruído branco (sem autocorrelação, sazonalidade, tendência nem efeito de temperatura), e o ARIMA e o SARIMAX no máximo empatam com a média.
- 06: o último ano do arquivo é cópia do anterior (2.859 de 2.863 vendas repetem o mesmo dia um ano antes).
- 08: os dados são 100 sorteios normais independentes escritos em 2 ms, e com sequências de um passo o erro da LSTM só mede a distância ao centro do treino (o limiar 0,8 fica entre 4,5 e 6,5 desvios).
- 09: na base o crescimento não depende de nada (R² abaixo de 1% por cultura, melhor célula dentro de 500 embaralhamentos), mas com o prompt original dois modelos Qwen chamam as médias de julho de "ideais".
- Estudo de caso: o faturamento é convertido para float.

## Cluster Spark local

Em [cluster/](cluster) está o cluster standalone multinó do capítulo 8, com Docker Compose (master, workers, history server; testado no CI) e uma versão em PowerShell que sobe a mesma topologia direto no Windows.

## Como rodar

```
python -m venv .venv
.venv\Scripts\activate           # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
jupyter lab
```

O PySpark precisa de Java 17 ou mais novo. No Windows, o Spark não grava arquivos (parquet, checkpoints, streaming) sem o `winutils.exe` em `HADOOP_HOME`; os testes que gravam são pulados lá e rodam no CI, em Linux.
