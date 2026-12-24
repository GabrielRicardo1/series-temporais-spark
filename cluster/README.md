# Local multi-node Spark cluster

**English** · [Português](README.pt-BR.md)

A Spark standalone cluster on one machine: a master, two or more workers and, in the Docker version, a history server. Chapter 8 of the course builds it with Docker Compose; the later projects can submit jobs to it instead of running Spark in local mode.

There are two ways to bring it up, because the machine I study on has no WSL and no admin rights, so Docker Desktop has no engine to run on.

| | Docker Compose ([docker/](docker)) | Native Windows ([windows/](windows)) |
|---|---|---|
| nodes | one container per node | one JVM per node, all on 127.0.0.1 |
| Spark | 3.5.6, Python 3.11, Java 17 inside the image | the Spark bundled with pip's pyspark |
| history server | yes, port 18080 | no (writing event logs on Windows needs winutils) |
| where it was tested | GitHub Actions, `cluster` job in [tests.yml](../.github/workflows/tests.yml) | my notebook |

[jobs/cluster_check.py](jobs/cluster_check.py) is the test for both: it waits for the executors, runs a job with eight partitions and a shuffle, and fails unless every executor got tasks.

## Docker Compose

```
cd cluster/docker
docker compose up -d --build --scale spark-worker=2 --wait
docker exec spark-master spark-submit jobs/cluster_check.py --executors 2
docker compose down
```

Master UI on http://localhost:9090, history server on http://localhost:18080. `jobs/` and `../projects` are mounted read-only in every node and `cluster/output` is mounted for results, so all nodes see the same files.

Differences from the course's compose file:

- Each worker is limited to 2 cores and 2 GB (`SPARK_WORKER_CORES`, `SPARK_WORKER_MEMORY`). Without that every worker offers all the host's cores, and two workers on a 12-core notebook announce 24.
- Workers and the history server wait for the master's healthcheck (`condition: service_healthy`); in the original the healthcheck exists but nothing waits for it.
- The image takes pyspark from `SPARK_HOME` instead of installing it again with pip, uses the slim Python base and pins every package in `requirements.txt`.
- The log level is WARN with INFO for the master and worker, so worker registration and executor launches show up in `docker compose logs`. At ERROR they disappear.

## Native Windows

```
.\cluster\windows\start-cluster.ps1 -Workers 2 -Cores 2 -Memory 2g
python cluster\jobs\cluster_check.py --master spark://127.0.0.1:7077 --executors 2
.\cluster\windows\stop-cluster.ps1
```

Master UI on http://127.0.0.1:9090, workers on 9091 and up. Logs, work directories and PIDs go to `%LOCALAPPDATA%\spark-cluster`. Everything binds to 127.0.0.1, so nothing is exposed to the network. It needs `JAVA_HOME` pointing to Java 17 or later.

On my notebook (12 threads, two workers with 2 cores each) the check registered both executors and split the tasks 7 and 8 between them. Jobs that compute and collect work; jobs that write parquet or CSV through Spark fail without `winutils.exe`, as in local mode.
