# House prices from sales at irregular dates

**English** · [Português](README.pt-BR.md)

Project 6 of the course, chapter 14. The data has 32,440 property sales (date, price, house or apartment, number of bedrooms) on arbitrary dates from February 2011 to July 2024. The course turns it into a monthly series by averaging the log price, drops the property type, rounds the mean bedroom count, feeds year and month to a linear regression, scores the MAE on the last 20% of months and forecasts August 2024 for "a 4-bedroom property". The chapter's challenge is to convert everything to PySpark and run it on the cluster.

I reproduced the course numbers (MAE of 0.0577 in log, forecast of 727,728.53) in pandas and in Spark, checked the data and each step, and replaced the plain average with a per-type index adjusted for the mix of sales, which is how house price indices deal with irregular sales.

Notebooks (in Portuguese): [1. the course pipeline](01_course_pipeline.ipynb) · [2. index by property type](02_mix_adjusted_index.ipynb) · [3. PySpark and the job](03_pyspark.ipynb)

## Findings

- The last year of the file is a copy of the year before. From 27 July 2023 on, 2,859 of 2,863 sales repeat a sale on the same day one year earlier, with the same price, type and bedrooms (from 1 to 26 July 2023 it is 2 of 247). That is why there is no sale on 29 February 2024, and 12 of the course's 33 test months are this repetition. I reproduce the course with the whole file and evaluate everything on the 29,577 real sales, up to 26 July 2023.
- The course's ADF test ("both series are stationary") runs on the columns in file order, which has all houses first and then all apartments, with no fixed gap between rows. On the monthly average, the series the course models, ADF does not reject a unit root and KPSS rejects stationarity.
- Houses and apartments are two markets. From 2013 to 2022 a 3-bedroom house went up 40% and a 2-bedroom apartment 13%, almost all of it between 2013 and 2014; from 2014 to 2022 it did not move. Meanwhile the apartment share of sales went from 12% to 26%. The course's average rises 28% over the period; a fixed basket of properties, 36%.
- After rounding, the bedrooms column is 3 in 156 of 162 months. Its coefficient comes from the other 6 (two of them with 2 and 3 sales), and the "4 bedrooms" in the final forecast means "a month whose rounded average came out as 4". With 3, the same forecast drops by 70 thousand.
- On the monthly series, over 16 origins with a 12-month horizon, the course regression, the mean of the last 12 months and the seasonal naive tie at about 0.039 MAE in log. On the course's single split the regression loses to all three because it extends a trend that stopped in 2022. On the apartment index its error is twice that of the recent mean.
- Sale by sale (6,160 sales from November 2021 to July 2023, trained up to October 2021), the course regression has a median error of 19.4%; the recent median of the same type and bedroom count has 14.2%, and the index with bedroom effects 15.1%. On 2-bedroom and 1-bedroom apartments the course error is 40% and 55%. With no location or floor area in the data, about 14% looks like the floor.
- Forecast to July 2025: each type's index held at the mean of its last 12 months, with a 10% to 90% band from a 24-month backtest. A 4-bedroom house comes out at about 770 thousand, and a single sale in that segment falls between about 590 thousand and 1.1 million in 80% of cases.
- In Spark the course pipeline (`VectorAssembler`, `StandardScaler`, `LinearRegression`) gives the same MAE and forecast, and the per-type index, with `StringIndexer`, `OneHotEncoder` and normal equations, matches numpy to 1e-13.

![Index by property type, and the course average against a fixed basket](figures/index_by_kind.png)

![Median error per sale, by type and bedrooms](figures/sale_errors.png)

## Files

| file | contents |
|---|---|
| [irregular_sales.py](irregular_sales.py) | loading, the copy check, the course pipeline, per-type index, monthly backtest, per-sale predictions and the Spark versions |
| [jobs/train.py](jobs/train.py) | course pipeline and index trained with Spark ML, for `spark-submit` |
| [test_irregular_sales.py](test_irregular_sales.py) | 13 tests: course numbers, the copied year, index recovering planted values, backtest that never sees the future, Spark against pandas and numpy, the job |
| [data/sales.csv](data/sales.csv) | the course file, unchanged |
| [output/](output) | backtest tables, per-sale errors, forecasts and the job outputs |
| [figures/](figures) | charts used here and in the notebooks |

## Running it

From the repository root, with the root `requirements.txt` installed:

```
python -m pytest projects/06-irregular-series
python projects/06-irregular-series/jobs/train.py          # local[*]
```

On the chapter 8 cluster ([cluster/](../../cluster)):

```
spark-submit --master spark://127.0.0.1:7077 projects/06-irregular-series/jobs/train.py
docker exec spark-master spark-submit projects/06-irregular-series/jobs/train.py --out /opt/spark/output/06-irregular-series
```

The notebooks and tests ran in `local[*]` on Windows. The job also ran on the chapter 8 native Windows cluster (master and two 2-core workers on 127.0.0.1) in 65 s, with the same numbers and the same index as local mode. The Docker compose does not run on this machine and is tested in CI only. Saving the pipeline with `--model-dir` writes through Hadoop, which needs `winutils.exe` on Windows; that test is skipped here and runs in CI.
