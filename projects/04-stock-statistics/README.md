# Project 4: statistical tests on stock prices

**English** · [Português](README.pt-BR.md)

Chapter 12 of the course. Three scripts download ten years of Microsoft and Apple quotes from Yahoo Finance (2013-06-30 to 2023-06-30), load them into Spark and run a series of tests on the `Close` column: Shapiro-Wilk, Anderson-Darling and Levene (script 1), ADF, KPSS, Phillips-Perron and Ljung-Box (script 2) and Granger causality between the two stocks (script 3).

I reran the three scripts on the same window and then asked each test the question it can answer. On the price itself almost everything rejects, for one reason: the series has a trend and a unit root. On daily log returns the same tests describe things that matter for risk: fat tails, volatility that comes in clusters, and no stable lead-lag relation between the two stocks once the market is accounted for. The last notebook runs the whole battery on the 30 Dow Jones stocks with Spark, which is where Spark earns its place in this project.

![p-value of the Granger test, Microsoft to Apple, under four versions of the test](figures/granger_specs.png)

## What came out

| test | on the price (course) | on the daily log return |
|---|---|---|
| Shapiro-Wilk, Anderson-Darling, Jarque-Bera | reject, because of the trend | reject: excess kurtosis 8.7, 17 days beyond 4 standard deviations where the normal expects 0.16 |
| Levene | the two halves differ because the price went up | annual volatility goes from 15% (2017) to 44% (2020), p around 1e-37 |
| ADF, Phillips-Perron, KPSS | unit root, also in the log price with a trend | stationary |
| Ljung-Box | Q = 98,000, the price today looks like yesterday's | lag-1 autocorrelation of -0.13, almost all from March 2020 (-0.03 without 2020) |
| Ljung-Box on squared returns, ARCH-LM | | strong volatility clustering; gone in the standardized residuals of a GARCH(1,1) with t errors |
| Granger, MSFT to AAPL, 1 lag | p < 0.001 | p = 0.0015 with the plain F, 0.025 with HC3 robust errors, 0.48 with SPY lags as a control |

The course's Granger test on prices finds causality both ways. With a unit root and no cointegration (Engle-Granger p = 0.31) the statistic does not follow an F distribution, so those p-values carry no information. On returns, what is left weakens with heteroskedasticity-robust errors and disappears at lag 1 once the S&P 500 ETF enters the regression. SPY itself "Granger-causes" both stocks, which only reflects its own negative autocorrelation during the 2020 crash.

Since Granger is a question about forecasting, I also forecast. Refitting every day from July 2020 on (754 one-day forecasts of Apple's return), adding Microsoft's lagged return raises the RMSE from 1.970% (forecast zero) to 1.984%, and Diebold-Mariano finds no model that differs from the naive forecast.

On the Dow 30, all 31 series reject normality and show volatility clustering. Of the 870 ordered pairs, 203 Granger tests give p < 0.05, where chance alone would give about 43; with SPY as a control, 98. After Benjamini-Hochberg at a 5% false discovery rate a single pair survives.

## Files

| file | content |
|---|---|
| [01_prices_and_normality.ipynb](01_prices_and_normality.ipynb) | script 1: Spark summary, normality and Levene on price and return, tails and VaR |
| [02_stationarity_and_autocorrelation.ipynb](02_stationarity_and_autocorrelation.ipynb) | script 2: ADF, KPSS, PP and Ljung-Box, ARCH-LM and GARCH(1,1) |
| [03_granger.ipynb](03_granger.ipynb) | script 3: Granger on prices and returns, robust errors, market control, year by year, out-of-sample backtest |
| [04_dow30_spark.ipynb](04_dow30_spark.ipynb) | the battery for 31 series with `applyInPandas` and 870 Granger pairs with `mapInPandas` |
| [stock_stats.py](stock_stats.py) | loading, the course tests, the return battery, Granger with controls and robust errors, Spark functions |
| [jobs/dow_tests.py](jobs/dow_tests.py) | notebook 4 as a `spark-submit` job |
| [data/](data) | Yahoo Finance snapshot: `close.csv` (the course column) and `adj_close.csv` (Dow 30 and SPY, adjusted for dividends) |
| [test_stock_stats.py](test_stock_stats.py) | 16 tests: the Granger function against statsmodels, planted lead-lag and common driver, no look-ahead in the forecaster, Spark against pandas |

## Running it

From the repository root, with the root `requirements.txt` installed:

```
python -m pytest projects/04-stock-statistics
python projects/04-stock-statistics/jobs/dow_tests.py          # local[*]
```

In the chapter 8 cluster ([cluster/](../../cluster)):

```
docker exec spark-master spark-submit projects/04-stock-statistics/jobs/dow_tests.py --out /opt/spark/output/04-stock-statistics
```

The notebooks and the job were run in `local[*]` on Windows. The job collects the results to the driver and writes the CSVs with pandas, so it needs no Hadoop writes. `stock_stats.refresh_snapshot()` downloads the data again; tests and CI read only the CSVs.

Data from Yahoo Finance through `yfinance`, for study only.
