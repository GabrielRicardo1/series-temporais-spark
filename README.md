# Time series and real-time analytics with Spark

**English** · [Português](README.pt-BR.md)

Projects from the course Time Series Modeling and Real-Time Analytics with Apache Spark and Databricks, one of the six courses in the Data Science Academy's Data Scientist 4.0 program. Seven of the ten course projects are here, with the chapter 8 cluster and the first part of the Databricks case study; projects 3, 7 and 10 and the second part of the case study were left out.

Every model is compared with the naive and seasonal naive forecasts and evaluated only on data after the forecast origin (expanding window, never shuffled rows). The shared pieces for that live in [`tslib`](tslib): metrics (MAE, RMSE, sMAPE, MASE), baselines and the backtest loop. Where the course data is synthetic or unclear, the project also runs on public data (EPE electricity consumption, IBGE retail and crop surveys, Yahoo Finance quotes, Wikimedia pageviews, NAB sensor data, NASA POWER and Open-Meteo weather). Notebook text and charts are in Portuguese; code, file names and comments are in English.

## Projects

| # | project | techniques | outcome |
|---|---|---|---|
| 01 | [Active users on a website](projects/01-active-users) | decomposition, ADF and KPSS, log, Box-Cox and differencing, exponential smoothing, ARIMA, SARIMAX, weekly expanding-window backtest, hour-of-week regression | Over 13 weekly origins, an hour-of-week model with trend has MAE 67 against 85 for the weekly seasonal naive and 139 for the course SARIMAX, and it also wins on hourly Wikipedia pageviews (14% lower MAE) |
| 02 | [Monthly sales forecast with PySpark](projects/02-sales-forecast) | Spark ML pipeline (OneHotEncoder, LinearRegression, SQLTransformer), train and deploy jobs, backtest spread over Spark with applyInPandas, IBGE retail survey | On real Brazilian retail sales, a regression on log sales with trend and month dummies is ahead until 2014 and ties with the seasonal naive from 2015 to 2026; on the course series it errs 56% less than the seasonal naive |
| 04 | [Statistical tests on stock prices](projects/04-stock-statistics) | normality, Levene, ADF/KPSS/Phillips-Perron, Ljung-Box, ARCH-LM, GARCH(1,1), Granger with robust errors and market control, Benjamini-Hochberg, `applyInPandas`/`mapInPandas` over the Dow 30 | Of 870 Dow 30 pairs, one survives a 5% FDR. The Granger result from MSFT to AAPL (p < 0.001 on prices) disappears on returns once SPY enters as a control (p = 0.48) and does not improve out-of-sample forecasts |
| 05 | [Monthly electricity demand in the food industry](projects/05-energy-demand) | ACF/PACF order identification, ADF and KPSS, AIC search with auto_arima, SARIMAX with temperature, damped Holt-Winters, expanding-window backtest, interval coverage, per-state backtest with groupBy and applyInPandas | On EPE's monthly electricity consumption of the food industry, SARIMA(0,1,1)(0,1,1) read off the ACF errs 4.3% a month in São Paulo against 5.4% for the seasonal naive, auto_arima re-run at each origin errs 4.8%, and temperature changes nothing even when its future value is known. Across 22 states on Spark, weighted by consumption: 4.2% against 5.4% |
| 06 | [House prices from sales at irregular dates](projects/06-irregular-series) | irregular series aggregated by month, ADF and KPSS, time-dummy hedonic regression, per-type index and fixed basket, expanding-window backtest, per-sale prediction, Spark ML `Pipeline` with `StringIndexer`, `OneHotEncoder` and normal equations | From 2013 to 2022 houses rose 40% and apartments 13%, and because the apartment share doubled a simple monthly average rises 28% where a fixed basket rises 36%; sale by sale, the recent median of the same type and bedroom count has a 14.2% median error against 19.4% for the course regression |
| 08 | [IoT sensor anomalies in real time](projects/08-iot-anomaly) | Spark VectorAssembler and StandardScaler, LSTM autoencoder in TensorFlow, reconstruction error, Structured Streaming from a socket with foreachBatch, sliding windows, event-level evaluation on labeled failures (NAB) | On a real machine temperature series with 4 labeled failures, trained on the first week, a lower limit learned from that week catches all 4 with 5 false alarms; the network fed 3-hour windows catches all 4 with 30 to 44 false alarms in ten weeks, and the course pipeline catches 2 |
| 09 | [Crop growth with PySpark and an LLM](projects/09-crop-growth) | Spark ML regression, permutation test run in Spark, applyInPandas detrending and backtest, IBGE municipal yields with NASA POWER climate, open LLM (Qwen2.5) inside mapInPandas tasks, number check on generated text | On real yields, December to February rain moves Rio Grande do Sul soybean 18% per mm/day, and adding it to the trend cuts the in-season state yield error from 28% to 17% (2013 to 2024). Qwen2.5-0.5B misread a number in 17 of its 18 notes; the number check caught 4 |

![One validation week: observed, course SARIMAX, weekly seasonal naive and the hour-of-week model, project 1](projects/01-active-users/figures/validation_week.png)

![January to June 2025: course model, new pipeline and interval, project 2](projects/02-sales-forecast/figures/forecast_2025.png)

![p-value of the Granger test, Microsoft to Apple, under four versions of the test, project 4](projects/04-stock-statistics/figures/granger_specs.png)

![Error by horizon in São Paulo: seasonal naive, damped Holt-Winters, fixed SARIMA and auto_arima SARIMA, project 5](projects/05-energy-demand/figures/backtest_horizon_sp.png)

![Index by property type, and the course average against a fixed basket, project 6](projects/06-irregular-series/figures/index_by_kind.png)

![Alarms from each detector along the machine temperature series, project 8](projects/08-iot-anomaly/figures/machine_alarms.png)

![Summer rain against Rio Grande do Sul soybean yield, project 9](projects/09-crop-growth/figures/rain_vs_soy.png)

## Case studies

| # | case study | techniques | outcome |
|---|---|---|---|
| 1 | [PostgreSQL, Airbyte and Databricks pipeline](case-studies/databricks-pipeline) (part 1; the Airbyte and Databricks steps did not run here, their output comes from the exported course notebook) | PostgreSQL source (Docker, SQL), Airbyte replication to Databricks, PySpark over the landed tables, Airbyte metadata and append-mode dedup, JDBC, integrity checks, saveAsTable | The pipeline restores the source types, since Airbyte lands NUMERIC(10,2) as decimal(38,10), and checks the referential integrity the lakehouse does not enforce (the two tables came from syncs 31 minutes apart). All six sales predate the customer's signup date, because data_cadastro defaults to the load date |

## Notes on the course material

Points about the course data and code, detailed in each project README.

- 01: both datasets are well-known practice sets with new dates. RMSE in log is compared with RMSE in users; on one scale the ARIMA ties with the naive forecast and the 24-hour seasonal naive beats all five models.
- 02: the series is AirPassengers again. The original model scores R² 0.75 to 0.88 (median 0.84) on a random split and 0.18 on a time split.
- 04: the Granger test runs on prices.
- 05: the files are white noise (no autocorrelation, season, trend or temperature effect), and the ARIMA and SARIMAX tie with the mean at best.
- 06: the last year of the file is a copy of the year before (2,859 of 2,863 sales repeat the same day one year earlier).
- 08: the data is 100 independent normal draws written within 2 ms, and with one-step sequences the LSTM error just measures distance from the training center (the 0.8 threshold sits at 4.5 to 6.5 standard deviations).
- 09: growth depends on nothing in the data (R² under 1% per crop, best cell within 500 shuffles), yet given the original prompt two Qwen models call the July averages "ideal".
- Case study: revenue is cast to float.

## Local Spark cluster

[cluster/](cluster) has the multi-node standalone cluster from chapter 8, with Docker Compose (master, workers, history server; tested in CI) and a PowerShell version that runs the same topology natively on Windows.

## Running it

```
python -m venv .venv
.venv\Scripts\activate           # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
jupyter lab
```

PySpark needs Java 17 or later. On Windows, Spark cannot write files (parquet, checkpoints, streaming) without `winutils.exe` under `HADOOP_HOME`; the tests that write are skipped there and run in CI on Linux.
