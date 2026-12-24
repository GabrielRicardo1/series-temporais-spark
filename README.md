# Time series and real-time analytics with Spark

**English** · [Português](README.pt-BR.md)

Notes and projects from the course Time Series Modeling and Real-Time Analytics with Apache Spark and Databricks, one of the six courses in the Data Science Academy's Data Scientist 4.0 program.

Every model is compared with the naive and seasonal naive forecasts and evaluated only on data after the forecast origin (expanding window, never shuffled rows). The shared pieces for that live in [`tslib`](tslib): metrics (MAE, RMSE, sMAPE, MASE), baselines and the backtest loop. Where the course data is synthetic or unclear, the project also runs on a public series (ONS electricity load, Wikimedia pageviews, B3 quotes). Notebook text and charts are in Portuguese; code, file names and comments are in English.

## Projects

| # | project | techniques | outcome |
|---|---|---|---|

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
