# Active users on a website

**English** · [Português](README.pt-BR.md)

Project 1 of the course, spread over chapters 4 to 6. The course starts with a monthly series of active users and works through decomposition, stationarity tests, transformations, smoothing and differencing. Then it switches to an hourly series, splits off the last 2,230 hours for validation, fits five models (naive, simple and double exponential smoothing, ARIMA and SARIMAX), picks SARIMAX by RMSE and forecasts a file of new hours.

I redid each step and put every model on the same scale. I evaluated the hourly forecasts week by week instead of with one 93-day split, and ran the same comparison on a real website series: hourly pageviews of the Portuguese Wikipedia.

Notebooks (in Portuguese): [1. monthly series and stationarity](01_monthly_stationarity.ipynb) · [2. hourly forecast](02_hourly_forecast.ipynb) · [3. Wikipedia check](03_wikipedia_check.ipynb)

## What came out

- Both datasets are well-known practice sets with new dates. From the tenth month on, the monthly series is AirPassengers (Box and Jenkins, 1949 to 1960) moved to 2013 to 2024. The hourly series has the shape of JetRail (Analytics Vidhya) moved 9 years ahead. The files show the move themselves: the new-hours file skips 2024-02-29 while its ids stay consecutive (2015 had no leap day), and the two weak days of the week land on Wednesday and Thursday in the course calendar but on Saturday and Sunday once the dates go back 9 years.
- Stationarity: after the log and a first difference, the course takes a second difference at lag 2 to "remove seasonality". The ADF test passes, but the ACF still has its spike at 12 and the standard deviation goes up from 0.106 to 0.159. Three of the four differencings I compared pass the ADF test, and only log + lag 1 + lag 12 removes both trend and seasonality. Its ACF points straight at SARIMA(0,1,1)(0,1,1,12). The course never forecasts the monthly series; over three 12-month origins, damped Holt-Winters and that SARIMA reach MASE 0.61 and 0.77 against 1.18 for the seasonal naive.
- The course compares RMSE on two scales: users for naive and smoothing, log users for ARIMA and SARIMAX. That is where "we cut the error considerably" (195 to 0.50) comes from. On the same scale ARIMA(2,1,0) ties with the naive forecast (191 against 195), SARIMAX reaches 178, and the plain seasonal naive at 24 hours (151) beats all five course models. The course also says the series has no seasonality and gives SARIMAX a 12-hour season; the series has daily and weekly cycles (24 and 168 hours).
- Backtest with one-week forecasts from 13 weekly origins over the course's validation period: a regression of log users on a trend plus one effect per hour of the week, fitted on the last 12 weeks, has an MAE of 67 users per hour. That compares with 85 for the weekly seasonal naive and 139 for the course's SARIMAX, and the model beats the seasonal naive in 12 of the 13 weeks. The 12-week window was picked on 26 earlier weeks, before looking at the validation period.
- On the Wikipedia series (January 2023 to November 2026, Brasília time) the same procedure picks 8 weeks and errs 14% less than the weekly seasonal naive, winning 9 of 13 weeks. The course's models without seasonality end up 5 to 90 times worse; Holt with alpha 0.9 extrapolates the slope of the last few hours and blows up. Along the way: human pageviews in 2026 are 29% below 2024, with the fall starting around April 2025.
- New hours: the model is refitted on the full series and steps ahead are counted by id, because of the missing leap day. The 10% to 90% interval comes from the backtest errors, pooled by day ahead, and covers 79% of the validation hours. The file runs seven months ahead and the fitted growth (3.1% a week) makes the last week 2.2 times the last observed one; only the first seven days are backed by the backtest.

![One validation week: observed, course SARIMAX, weekly seasonal naive and the hour-of-week model](figures/validation_week.png)

![MAE over the 13 validation weeks](figures/validation_mae.png)

## Files

| file | contents |
|---|---|
| [active_users.py](active_users.py) | loading, ADF and KPSS table, the course models, the hour-of-week model, backtest intervals, forecast of new hours, hourly Wikipedia pageviews |
| [predict.py](predict.py) | command line forecast of the new hours |
| [test_active_users.py](test_active_users.py) | 12 tests, no network |
| [data/](data) | the course files renamed: `monthly_users.csv`, `hourly_users.csv`, `new_hours.csv` |
| [output/](output) | saved backtests (the SARIMAX one takes about 10 minutes) and `forecast_new_hours.csv` |
| [figures/](figures) | charts used here and in the notebooks |

```
python -m pytest projects/01-active-users
python projects/01-active-users/predict.py --hours 168 --out forecast.csv
```

The Wikipedia series is downloaded on the first run of notebook 3 and cached in `data/raw` at the repository root.
