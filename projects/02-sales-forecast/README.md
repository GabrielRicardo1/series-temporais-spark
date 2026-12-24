# Monthly sales forecast with PySpark

**English** · [Português](README.pt-BR.md)

Project 2 of the course (chapter 9). The course ships three scripts: a Spark job that fits an MLlib linear regression on year and month number, scores it on a 70/30 `randomSplit` and saves the `PipelineModel`; a deploy job that loads the model and forecasts January to June 2025; and a pandas script that plots those six points. The data is a monthly sales series from January 2013 to December 2024.

I kept the Spark ML pipeline and the train/deploy split, changed the features and the evaluation, and then ran the same comparison on real sales: the IBGE monthly retail survey (PMC), Brazilian retail sales volume since 2000.

Notebooks (in Portuguese): [1. the course model](01_course_model.ipynb) · [2. Brazilian retail sales](02_retail_sales.ipynb)

## Course data

The "sales" are AirPassengers again, the same series as the monthly part of [project 1](../01-active-users), here with only the first three months changed by one or two units.

With `randomSplit` the course model scores R² between 0.75 and 0.88 depending on the seed (RMSE 35 to 56). The test months sit between training months, so the year coefficient is estimated with 2022 to 2024 already in the training set. Trained up to 2021 and tested on 2022 to 2024, the same model gets RMSE 71 and R² 0.18.

The month enters as a number from 1 to 12, so a linear model has one slope for it: every month sells 2.2 units more than the previous one and the yearly peak has to fall in December. The series peaks in July and August. The replacement is still an MLlib `LinearRegression`, inside a pipeline with a one-hot month (`OneHotEncoder`, December as base), a linear trend, log sales as the label and a final `SQLTransformer` that returns `exp(prediction)`, so the saved model forecasts in sales units. It is fitted on the last 84 months; the window was picked on origins from December 2016 to November 2019 and evaluated afterwards.

Backtest, 1 to 6 months ahead, one origin per month from December 2019 to June 2024 (55 origins):

| model | MAE | MASE |
|---|---|---|
| log, trend and month dummies, 84 months | 17.0 | 0.64 |
| seasonal naive | 38.2 | 1.44 |
| course model (year and month as numbers) | 52.2 | 1.96 |
| naive | 72.4 | 2.72 |

The course model loses to the seasonal naive, which only repeats last year's month. The new pipeline errs 56% less than the seasonal naive. Its errors lean upwards (growth slows down in the last years and a log-linear trend keeps the old pace), so the 80% interval for 2025, taken from the backtest errors, sits mostly below the point forecast.

![January to June 2025: course model, new pipeline and interval](figures/forecast_2025.png)

## Real retail sales

PMC volume index (IBGE, SIDRA table 8880, 2022 = 100, not seasonally adjusted), January 2000 to October 2026, saved in `data/` on 2026-12-24 because the IBGE revises recent months. Volume grew 5.2% a year from 2000 to 2013 and 0.7% a year from 2013 to 2025, with the 2014 to 2016 recession taking 10% off the level. December is 31% above the yearly average.

Same models, same backtest. The window is picked on origins from December 2007 to November 2014 and evaluated from December 2014 to April 2026 (137 origins):

| model | MAE, picking (2008-2014) | MAE, evaluation (2015-2026) |
|---|---|---|
| log, trend and month dummies, 36 months | 2.14 | 3.65 |
| seasonal naive | 5.23 | 3.54 |
| course model | 7.48 | 11.03 |
| log, trend and month dummies, whole history | 6.25 | 16.86 |

Up to 2014 the regression had less than half the error of the seasonal naive. After that the advantage is gone: 3% more error, closer to the actual value in 49% of the forecasts, and the order holds with 2020 and 2021 left out. It loses in the years the trend turns. In 2015 it still projects the 2012 to 2014 growth while sales fall; in 2017 it projects the recession's decline while sales recover. The seasonal naive assumes zero growth and is closest to right exactly then.

![MAE by year of the forecast month, seasonal naive and the 36-month regression](figures/retail_error_by_year.png)

The 24-month window does best in the evaluation (10% below the seasonal naive), but it came second in the picking period, so switching to it now would mean choosing on the test.

## Spark

- `sales.seasonal_pipeline()` and `sales.course_pipeline()` are the MLlib pipelines; [`jobs/train.py`](jobs/train.py) and [`jobs/deploy.py`](jobs/deploy.py) are the course's two jobs rewritten around them, runnable with `spark-submit` or plain `python`.
- The backtest refits every model at every origin: 910 fits for the course data and 2,210 for the PMC. `sales.spark_backtest` turns each (origin, model) pair into a row and runs them with `groupBy().applyInPandas()`, one refit per Python worker task, the same layout used to fit one model per store or product. Inside a task the regression is solved with numpy, because one MLlib fit costs about 4 seconds of job overhead here. Tests check that the numpy version gives the same forecasts as the MLlib pipeline and that `spark_backtest` returns the same table as `tslib.validation.backtest`.

What ran where: the notebooks and every test except one ran locally on Windows with `local[*]` (PySpark 4.3, Java 21). Saving the `PipelineModel` goes through Hadoop file APIs, which need `winutils.exe` on Windows, so the train and deploy pair is a `writes` test that runs only in CI on Linux; in the notebooks the model is fitted and used in the same session.

## Files

| file | contents |
|---|---|
| [sales.py](sales.py) | data loading (course CSV, PMC from SIDRA), calendar columns in pandas and Spark, the two MLlib pipelines, their numpy versions, the Spark backtest, intervals |
| [jobs/train.py](jobs/train.py) | scores the last 12 months, refits on everything and saves the pipeline |
| [jobs/deploy.py](jobs/deploy.py) | loads the pipeline and forecasts the next months to CSV |
| [test_sales.py](test_sales.py) | 13 tests, no network; 4 start a local Spark session, 1 also writes |
| [data/](data) | `sales.csv` (course file), `pmc_retail_volume.csv` (PMC snapshot) |
| [output/](output) | saved backtests, the course's 20 random splits, forecasts for 2025 and for November 2026 to April 2027 |
| [figures/](figures) | charts used here and in the notebooks |

```
python -m pytest projects/02-sales-forecast
python projects/02-sales-forecast/jobs/train.py --model model     # needs winutils.exe on Windows
python projects/02-sales-forecast/jobs/deploy.py --model model --months 6
```
