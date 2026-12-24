# Usuários ativos em um site

[English](README.md) · **Português**

Projeto 1 do curso, distribuído nos capítulos 4 a 6. O curso começa com uma série mensal de usuários ativos e passa por decomposição, testes de estacionariedade, transformações, suavização e diferenciação. Depois troca para uma série horária, separa as últimas 2.230 horas para validação, ajusta cinco modelos (ingênua, suavização exponencial simples e dupla, ARIMA e SARIMAX), escolhe o SARIMAX pelo RMSE e prevê um arquivo de horas novas.

Refiz cada passo e coloquei todos os modelos na mesma escala. Avaliei as previsões horárias semana a semana, no lugar de um corte único de 93 dias, e repeti a comparação numa série real de site: visualizações por hora da Wikipédia em português.

Notebooks: [1. série mensal e estacionariedade](01_monthly_stationarity.ipynb) · [2. previsão horária](02_hourly_forecast.ipynb) · [3. conferência na Wikipédia](03_wikipedia_check.ipynb)

## O que saiu

- As duas bases são conjuntos de exercício conhecidos com datas novas. Do 10º mês em diante a série mensal é a AirPassengers (Box e Jenkins, 1949 a 1960) levada para 2013 a 2024. A horária tem a estrutura do JetRail (Analytics Vidhya), adiantada 9 anos. Os próprios arquivos mostram isso: o arquivo de horas novas pula o 29/02/2024 enquanto os ids seguem contínuos (2015 não teve 29 de fevereiro), e os dois dias fracos da semana caem em quarta e quinta no calendário do curso, mas em sábado e domingo quando as datas voltam 9 anos.
- Estacionariedade: depois do log e de uma primeira diferença, o curso aplica uma segunda diferença com defasagem 2 para "remover a sazonalidade". O ADF passa, mas a ACF continua com o pico em 12 e o desvio padrão sobe de 0,106 para 0,159. Três das quatro diferenciações que comparei passam no ADF, e só log + defasagem 1 + defasagem 12 tira tendência e sazonalidade. A ACF dela aponta direto para o SARIMA(0,1,1)(0,1,1,12). O curso não prevê a série mensal; em três origens de 12 meses, o Holt-Winters amortecido e esse SARIMA ficam com MASE de 0,61 e 0,77, contra 1,18 da ingênua sazonal.
- O curso compara RMSE em duas escalas: usuários na ingênua e nas suavizações, log de usuários no ARIMA e no SARIMAX. É daí que vem o "reduzimos de forma considerável o erro" (de 195 para 0,50). Na mesma escala o ARIMA(2,1,0) empata com a ingênua (191 contra 195), o SARIMAX chega a 178 e a ingênua sazonal de 24 horas (151) ganha dos cinco modelos do curso. O curso também diz que a série não tem sazonalidade e dá ao SARIMAX um período de 12 horas; a série tem ciclo diário e semanal (24 e 168 horas).
- Backtest com previsão de uma semana a partir de 13 origens semanais no período de validação do curso: uma regressão do log de usuários numa tendência e num efeito para cada hora da semana, ajustada nas últimas 12 semanas, tem MAE de 67 usuários por hora. A ingênua sazonal semanal fica em 85 e o SARIMAX do curso em 139, e o modelo ganha da ingênua sazonal em 12 das 13 semanas. A janela de 12 semanas foi escolhida em 26 semanas anteriores, antes de olhar a validação.
- Na série da Wikipédia (janeiro de 2023 a novembro de 2026, horário de Brasília) o mesmo procedimento escolhe 8 semanas e erra 14% menos que a ingênua sazonal semanal, ganhando em 9 de 13 semanas. Os modelos do curso sem sazonalidade ficam de 5 a 90 vezes piores; o Holt com alpha 0,9 leva adiante a inclinação das últimas horas e explode. De quebra: as visualizações humanas de 2026 estão 29% abaixo das de 2024, com a queda começando por volta de abril de 2025.
- Horas novas: o modelo é reestimado com a série inteira e os passos à frente são contados pelo id, por causa do 29 de fevereiro que falta. O intervalo de 10% a 90% sai dos erros do backtest, agrupados por dia à frente, e cobre 79% das horas da validação. O arquivo vai sete meses à frente e o crescimento estimado (3,1% por semana) deixa a última semana 2,2 vezes maior que a última observada; só os primeiros sete dias têm respaldo do backtest.

![Uma semana da validação: observado, SARIMAX do curso, ingênua sazonal semanal e o modelo de hora da semana](figures/validation_week.png)

![MAE nas 13 semanas de validação](figures/validation_mae.png)

## Arquivos

| arquivo | conteúdo |
|---|---|
| [active_users.py](active_users.py) | leitura, tabela de ADF e KPSS, os modelos do curso, o modelo de hora da semana, intervalos do backtest, previsão das horas novas, visualizações horárias da Wikipédia |
| [predict.py](predict.py) | previsão das horas novas pela linha de comando |
| [test_active_users.py](test_active_users.py) | 12 testes, sem rede |
| [data/](data) | os arquivos do curso renomeados: `monthly_users.csv`, `hourly_users.csv`, `new_hours.csv` |
| [output/](output) | backtests salvos (o do SARIMAX leva uns 10 minutos) e `forecast_new_hours.csv` |
| [figures/](figures) | gráficos usados aqui e nos notebooks |

```
python -m pytest projects/01-active-users
python projects/01-active-users/predict.py --hours 168 --out forecast.csv
```

A série da Wikipédia é baixada na primeira execução do notebook 3 e fica em cache em `data/raw`, na raiz do repositório.
