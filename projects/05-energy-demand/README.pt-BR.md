# Demanda mensal de energia elétrica na indústria de alimentos

[English](README.md) · **Português**

Projeto 5 do curso, capítulo 13. O curso tem dois scripts para o cluster Spark: um ajusta um ARIMA ao consumo mensal de energia de uma indústria de alimentos, o outro um SARIMAX com a temperatura como variável exógena. Os dois escolhem a ordem com o `auto_arima` do pmdarima pelo AIC, medem MAE e MSE no treino e num corte de teste e preveem os 12 meses de 2025. O Spark só lê o CSV; tudo depois do `toPandas()` roda no driver.

Testei se os dois arquivos do curso têm alguma coisa para modelar, refiz os dois modelos e depois levei a mesma pergunta para dados reais: o consumo mensal de energia da fabricação de produtos alimentícios (divisão 10 da CNAE) em cada estado, dos dados abertos da EPE, com temperatura da reanálise ERA5. O Spark ajusta e testa os modelos de todos os estados em paralelo.

Notebooks: [1. dados do curso](01_course_data.ipynb) · [2. São Paulo, dados da EPE](02_food_industry_sp.ipynb) · [3. todos os estados no Spark](03_states_spark.ipynb)

## O que saiu

- Os dois arquivos do curso parecem sorteados. Nenhuma das séries de consumo tem autocorrelação (Ljung-Box com p de 0,21 a 0,75), efeito de mês, ciclo anual ou tendência. A temperatura tem média 20,3 e desvio 4,9, os números que o script do curso usa para sortear a temperatura de 2025 (normal com média 20 e desvio 5), e também não tem ciclo anual (p = 0,54). Consumo contra temperatura: 0,40 por grau, p = 0,64. Com dados assim a melhor previsão é a média, e nenhum modelo passa de um empate com ela.
- ARIMA do curso: o AIC escolhe ARIMA(1,0,1) sem intercepto, com AR = 1,000 e MA = -0,967. As duas raízes quase se cancelam, e o que sobra é uma média móvel exponencial lenta. No corte de teste o MAE dele (37,1) empata com a média do treino (37,3). A primeira previsão dentro da amostra é 0, porque o modelo não tem intercepto; esse mês sozinho soma 8,5 ao MAE de treino e responde por 82% do MSE de treino, e é por isso que o curso mostra erro de treino maior que o de teste.
- SARIMAX do curso: a grade completa (umas 250 combinações, 21 minutos aqui) escolhe SARIMA(0,0,0)(0,0,1,12) com a temperatura em p = 0,35, e a média do treino ganha dele no teste (33,1 contra 33,7). Para 2025 o script passa 12 temperaturas sorteadas sem semente, então cada execução dá uma previsão diferente, e o intervalo não leva em conta essa incerteza. Em 11 origens nenhum modelo do curso ganha da média por mais de 3%.
- Dados da EPE, São Paulo (19,8% do consumo da indústria de alimentos do país em 2025): o arquivo traz o consumo faturado, e cada fatura cobre um ciclo de leitura de uns 30 dias; por isso fevereiro fatura 3,8% acima da média do ano mesmo com 28 dias. Dividir pelas horas do mês, o passo de costume para chegar a MW médios, cria um pico falso de 11,7% em fevereiro, e os modelos trabalham com os MWh faturados.
- Backtest em 28 origens (dez/2018 a set/2025, 1 a 12 meses à frente): o SARIMA(0,1,1)(0,1,1,12), lido da ACF, e o Holt-Winters amortecido erram 4,3% em média, contra 5,4% da ingênua sazonal. O SARIMA que o `auto_arima` escolhe de novo em cada origem erra 4,8%; rodado uma vez por ano, ele escolheu 8 ordens diferentes em 8 anos, com d = 0 até 2022 numa série que cresce. O ganho diminui com o horizonte (3,0% contra 4,5% um mês à frente, 5,3% para os dois no 12º mês), e no total de 12 meses, que é o número de um contrato anual de energia, fica em 3,6% contra 4,0%, com o SARIMA à frente em 15 das 28 origens.
- Temperatura: um grau acima do normal sobe o consumo em 0,20% (p = 0,33). No backtest, o SARIMA com a anomalia de temperatura erra 4,29% usando a média histórica do mês como valor futuro e 4,30% usando a temperatura que de fato aconteceu, contra 4,31% sem ela. Nem conhecendo o futuro a temperatura acrescenta alguma coisa na escala do mês.
- O intervalo de 80% do modelo cobriu 73% dos meses do backtest. Previsão para 2027: 5,81 TWh, 5,4% acima de 2025, ou 663 MW médios (80% entre 623 e 704).
- Todos os estados com dados completos no Spark (22 estados, `groupBy("uf").applyInPandas`, 14 origens semestrais, 57 minutos em 6 núcleos locais): pesando pelo consumo, o SARIMA de ordem fixa erra 4,2%, o do `auto_arima` 4,3%, o Holt-Winters 4,4% e a ingênua sazonal 5,4%. Nos sete maiores estados (80% do consumo) o SARIMA fica entre 2,8% e 5,0% e ganha da ingênua sazonal em todos. Os estados pequenos são onde todo modelo falha: Alagoas erra de 22% a 28% com qualquer modelo, porque o consumo dobra em jan/2021 e oscila entre 10 e 20 MW médios em 2023. Com 15 a 40 MW médios, a abertura ou o fechamento de uma fábrica grande muda o estado inteiro.
- Com a temperatura observada, o erro do SARIMA cai mais de 2% em só 3 dos 22 estados; o Paraná (-8,1%) é o único caso claro, e pesando pelo consumo dá 4,17% contra 4,19%.

![Erro por horizonte em São Paulo, 28 origens](figures/backtest_horizon_sp.png)

![Erro por estado, ordenado pelo consumo de 2025](figures/states_mape.png)

## Arquivos

| arquivo | conteúdo |
|---|---|
| [energy_demand.py](energy_demand.py) | checagens dos dados do curso, download e leitura da EPE e do Open-Meteo, modelos (ingênua sazonal, Holt-Winters amortecido, SARIMA, SARIMA pelo AIC, SARIMA com temperatura), backtest, previsão final e backtest por estado no Spark |
| [jobs/state_backtest.py](jobs/state_backtest.py) | o backtest por estado como job do Spark (`python`, `spark-submit` ou o cluster Docker) |
| [test_energy_demand.py](test_energy_demand.py) | 14 testes, sem rede; dois deles sobem o Spark |
| [data/](data) | os arquivos do curso renomeados (`course_univariate.csv`, `course_temperature.csv`), `epe_food_uf.csv` (MWh por estado e mês) e `temperature_uf.csv` (temperatura média mensal da capital de cada estado) |
| [output/](output) | backtests salvos (São Paulo e todos os estados, do job do Spark), ordens do `auto_arima` por ano, cobertura do intervalo e `forecast_sp.csv` |
| [figures/](figures) | gráficos usados aqui e nos notebooks |

```
python -m pytest projects/05-energy-demand
python projects/05-energy-demand/jobs/state_backtest.py --step 6
docker exec spark-master spark-submit projects/05-energy-demand/jobs/state_backtest.py --out /opt/spark/output/05-energy-demand
```

Fontes: [EPE, consumo mensal de energia elétrica, dados abertos](https://www.epe.gov.br/pt/publicacoes-dados-abertos/dados-abertos/dados-do-consumo-mensal-de-energia-eletrica) (baixado em 24/12/2026, jan/2012 a out/2026); temperatura da API de dados históricos do [Open-Meteo](https://open-meteo.com/), reanálise ERA5 (CC BY 4.0), um ponto por capital.
