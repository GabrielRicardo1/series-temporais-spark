# Monthly electricity demand in the food industry

**English** · [Português](README.pt-BR.md)

Project 5 of the course, chapter 13. The course has two scripts for the Spark cluster: one fits an ARIMA to the monthly electricity consumption of a food plant, the other a SARIMAX with temperature as an exogenous variable. Both pick the order with pmdarima's `auto_arima` by AIC, report MAE and MSE on the training data and on one test split, and forecast the 12 months of 2025. Spark only reads the CSV; everything after `toPandas()` runs on the driver.

I checked whether the two course files have anything to model, redid both models, and then took the same question to real data: the monthly electricity consumption of the food manufacturing industry (CNAE division 10) in each Brazilian state, from EPE's open data, with temperature from the ERA5 reanalysis. Spark fits and backtests the models for every state in parallel.

Notebooks (in Portuguese): [1. course data](01_course_data.ipynb) · [2. São Paulo, EPE data](02_food_industry_sp.ipynb) · [3. every state on Spark](03_states_spark.ipynb)

## What came out

- The two course files look drawn at random. Neither consumption series has autocorrelation (Ljung-Box p from 0.21 to 0.75), a month effect, a yearly cycle or a trend. The temperature has mean 20.3 and standard deviation 4.9, the numbers the course script uses to simulate the 2025 temperature (a normal with mean 20 and sd 5), and no yearly cycle either (p = 0.54). Consumption against temperature: 0.40 per degree, p = 0.64. With data like this the best forecast is the mean, and no model can do better than tie with it.
- Course ARIMA: the AIC picks ARIMA(1,0,1) without intercept, with AR = 1.000 and MA = -0.967. The two roots nearly cancel, which leaves a slow exponential moving average. On the test split its MAE (37.1) ties with the training mean (37.3). The first in-sample prediction is 0, since the model has no intercept; that one month adds 8.5 to the training MAE and makes up 82% of the training MSE, which is why the course shows a training error above the test error.
- Course SARIMAX: the full grid (about 250 combinations, 21 minutes here) picks SARIMA(0,0,0)(0,0,1,12) with temperature at p = 0.35, and the training mean beats it on the test split (33.1 against 33.7). For 2025 the script passes 12 random temperatures without a seed, so every run gives another forecast, and the interval ignores that uncertainty. Over 11 origins no course model beats the mean by more than 3%.
- EPE data, São Paulo (19.8% of the country's food industry consumption in 2025): the file holds billed consumption, and each bill covers a reading cycle of about 30 days, so February bills 3.8% above the yearly mean despite having 28 days. Dividing by the hours in the month, the usual step to get average MW, creates a false February peak of 11.7%, so the models work on billed MWh.
- Backtest over 28 origins (December 2018 to September 2025, 1 to 12 months ahead): SARIMA(0,1,1)(0,1,1,12), read off the ACF, and damped Holt-Winters both err 4.3% on average against 5.4% for the seasonal naive. The SARIMA that `auto_arima` picks again at each origin errs 4.8%; run once a year, it chose 8 different orders in 8 years, with d = 0 until 2022 on a growing series. The gain shrinks with the horizon (3.0% against 4.5% one month ahead, 5.3% for both at twelve), and on the 12-month total, the number behind a yearly energy contract, it is 3.6% against 4.0%, with SARIMA ahead in 15 of 28 origins.
- Temperature: one degree above normal raises consumption by 0.20% (p = 0.33). In the backtest the SARIMA with the temperature anomaly errs 4.29% with the monthly normal as the future value and 4.30% with the temperature that actually happened, against 4.31% without it. Even knowing the future, temperature adds nothing at the monthly scale.
- The model's 80% interval covered 73% of the backtest months. Forecast for 2027: 5.81 TWh, 5.4% above 2025, or 663 average MW (80% from 623 to 704).
- Every state with complete data on Spark (22 states, `groupBy("uf").applyInPandas`, 14 half-yearly origins, 57 minutes on 6 local cores): weighted by consumption, the fixed SARIMA errs 4.2%, the `auto_arima` one 4.3%, Holt-Winters 4.4% and the seasonal naive 5.4%. In the seven largest states (80% of consumption) SARIMA stays between 2.8% and 5.0% and beats the seasonal naive in all of them. The small states are where every model fails: Alagoas errs 22% to 28% whatever the model, because its consumption doubles in January 2021 and swings between 10 and 20 average MW in 2023. At 15 to 40 average MW, one large plant opening or closing moves the whole state.
- With the observed temperature, the SARIMA error falls by more than 2% in only 3 of the 22 states; Paraná (-8.1%) is the one clear case, and weighted by consumption it is 4.17% against 4.19%.

![Error by horizon in São Paulo, 28 origins](figures/backtest_horizon_sp.png)

![Error by state, ordered by 2025 consumption](figures/states_mape.png)

## Files

| file | contents |
|---|---|
| [energy_demand.py](energy_demand.py) | course data checks, EPE and Open-Meteo download and parsing, forecasters (seasonal naive, damped Holt-Winters, SARIMA, AIC-selected SARIMA, SARIMA with temperature), backtest, final forecast, per-state backtest on Spark |
| [jobs/state_backtest.py](jobs/state_backtest.py) | the per-state backtest as a Spark job (`python`, `spark-submit` or the Docker cluster) |
| [test_energy_demand.py](test_energy_demand.py) | 14 tests, no network; two of them start Spark |
| [data/](data) | the course files renamed (`course_univariate.csv`, `course_temperature.csv`), `epe_food_uf.csv` (MWh per state and month) and `temperature_uf.csv` (monthly mean temperature of each state capital) |
| [output/](output) | saved backtests (São Paulo, and every state from the Spark job), `auto_arima` orders by year, interval coverage and `forecast_sp.csv` |
| [figures/](figures) | charts used here and in the notebooks |

```
python -m pytest projects/05-energy-demand
python projects/05-energy-demand/jobs/state_backtest.py --step 6
docker exec spark-master spark-submit projects/05-energy-demand/jobs/state_backtest.py --out /opt/spark/output/05-energy-demand
```

Sources: [EPE, monthly electricity consumption, open data](https://www.epe.gov.br/pt/publicacoes-dados-abertos/dados-abertos/dados-do-consumo-mensal-de-energia-eletrica) (downloaded on 2026-12-24, January 2012 to October 2026); temperature from [Open-Meteo](https://open-meteo.com/) historical weather API, ERA5 reanalysis (CC BY 4.0), one point per state capital.
