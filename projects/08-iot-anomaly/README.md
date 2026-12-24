# Real-time anomaly detection on IoT sensors

**English** · [Português](README.pt-BR.md)

Project 8 of the course, chapter 16. The course reads a history of sensor readings (temperature, humidity and pressure) with PySpark, standardizes it with `VectorAssembler` and `StandardScaler`, trains an LSTM autoencoder in TensorFlow and saves the model and the scaler parameters. At deploy time, Structured Streaming reads new readings from a socket and each micro-batch goes through the model; a reading is an anomaly when the reconstruction error is above 0.8. Everything runs on a Spark cluster in Docker.

I rebuilt training and deploy as jobs that run locally, on the native Windows cluster or on the repository's compose, looked at what the model does with one reading at a time, and tried the same idea on a real machine temperature series with labeled failures.

Notebooks (in Portuguese): [1. the course model](01_course_model.ipynb) · [2. temperature of an industrial machine](02_machine_temperature.ipynb)

## Findings

- The course history is 100 readings written within 2 milliseconds: independent normal draws, no difference between the nine sensors and no anomalies at all. There is no time series in this data.
- Each reading enters the LSTM as a one-step sequence, so the network has no past to remember. It is 50 thousand parameters with no bottleneck, learning to copy 3 numbers. The reconstruction error ends up measuring how far the reading is from the center of the training data, and the 0.8 threshold falls between 4.5 and 6.5 standard deviations. The three course anomalies sit 22, 157 and 2,126 standard deviations away (150% humidity, 180 °C, 1.5 hPa); any distance rule separates them.
- On simulated readings the autoencoder only flags half of them once the spike reaches about 5 standard deviations (5.5 for pressure). The rule "some column is beyond 4 standard deviations" is more sensitive, the same for all three columns, and needs no training.
- On the real series (NAB, temperature of a machine component every 5 minutes, 4 labeled anomalies), training on the first week only: the course pipeline as it stands catches 2 of the 4 failures. The same network fed 3-hour windows catches all 4 and warns 18 to 24 hours before each, but with 30 to 44 false alarms in ten weeks. The rule "temperature below the lowest seen in training" catches all 4 with 5 false alarms, and on the hardest failure it only warns minutes ahead.
- Deploy code: the course calls `batch_df.collect()` again for every anomaly, and nothing guarantees the rows come back in the same order, so the printed sensor may not be the one that fired. Here the batch is collected once, the threshold comes from the saved training run and `nc -lk 9999` became a Python script.

![Alarms from each detector along the machine series](figures/machine_alarms.png)

![Reconstruction error against the distance from the training center](figures/error_vs_distance.png)

## Files

| file | contents |
|---|---|
| [iot_anomaly.py](iot_anomaly.py) | data loading, the Spark scaler, the course autoencoder, reconstruction error, sliding windows, alarm events and evaluation against labeled windows |
| [jobs/train.py](jobs/train.py) | training: Spark reads and splits the data and fits the scaler, Keras trains the network; saves to `output/model` |
| [jobs/deploy.py](jobs/deploy.py) | Structured Streaming from a socket, `foreachBatch` with the saved model |
| [jobs/send.py](jobs/send.py) | serves readings on the socket (does the job of `nc -lk 9999`) |
| [test_iot_anomaly.py](test_iot_anomaly.py) | 13 tests, no network |
| [data/](data) | `sensors_course.csv` (the course file), `machine_temperature.csv` and the NAB labels |
| [output/](output) | the model trained by the job, alarm events for each detector and the seed results |
| [figures/](figures) | charts used here and in the notebooks |

```
pip install -r requirements.txt -r projects/08-iot-anomaly/requirements.txt
python -m pytest projects/08-iot-anomaly

python projects/08-iot-anomaly/jobs/train.py
python projects/08-iot-anomaly/jobs/send.py          # one terminal
python projects/08-iot-anomaly/jobs/deploy.py        # another
```

Each job's docstring also shows `spark-submit` on the native cluster and `docker exec` on the compose in [cluster/](../../cluster). Training ran locally and on the native Windows cluster. Streaming writes a checkpoint to disk, which on Windows needs `winutils.exe`; its test (a socket server in a thread, six readings, anomalies checked) runs only in CI, on Linux.

The machine series comes from the [Numenta Anomaly Benchmark](https://github.com/numenta/NAB) (`realKnownCause/machine_temperature_system_failure.csv`, MIT license).
