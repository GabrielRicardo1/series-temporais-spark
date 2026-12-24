# Cluster Spark multinó local

[English](README.md) · **Português**

Um cluster Spark standalone numa máquina só: um master, dois ou mais workers e, na versão Docker, um history server. O capítulo 8 do curso monta o cluster com Docker Compose; os projetos seguintes podem mandar jobs para ele em vez de rodar o Spark em modo local.

Há duas formas de subir, porque a máquina onde estudo não tem WSL nem permissão de administrador, e o Docker Desktop fica sem motor para rodar.

| | Docker Compose ([docker/](docker)) | Windows nativo ([windows/](windows)) |
|---|---|---|
| nós | um contêiner por nó | uma JVM por nó, todas em 127.0.0.1 |
| Spark | 3.5.6, Python 3.11, Java 17 dentro da imagem | o Spark que vem no pyspark do pip |
| history server | sim, porta 18080 | não (gravar event log no Windows exige winutils) |
| onde foi testado | GitHub Actions, job `cluster` do [tests.yml](../.github/workflows/tests.yml) | meu notebook |

O [jobs/cluster_check.py](jobs/cluster_check.py) é o teste das duas: espera os executores, roda um job com oito partições e um shuffle e falha se algum executor ficar sem tarefa.

## Docker Compose

```
cd cluster/docker
docker compose up -d --build --scale spark-worker=2 --wait
docker exec spark-master spark-submit jobs/cluster_check.py --executors 2
docker compose down
```

Interface do master em http://localhost:9090, history server em http://localhost:18080. `jobs/` e `../projects` entram somente leitura em todos os nós e `cluster/output` entra para os resultados, então todos os nós enxergam os mesmos arquivos.

O que mudei em relação ao compose do curso:

- Cada worker fica limitado a 2 núcleos e 2 GB (`SPARK_WORKER_CORES`, `SPARK_WORKER_MEMORY`). Sem isso cada worker oferece todos os núcleos da máquina, e dois workers num notebook de 12 núcleos anunciam 24.
- Os workers e o history server esperam o healthcheck do master (`condition: service_healthy`); no original o healthcheck existe, mas ninguém espera por ele.
- A imagem usa o pyspark do `SPARK_HOME` em vez de instalar de novo pelo pip, parte do Python slim e fixa a versão de todos os pacotes no `requirements.txt`.
- O log fica em WARN, com INFO para master e worker, para o registro dos workers e o lançamento dos executores aparecerem no `docker compose logs`. Em ERROR eles somem.

## Windows nativo

```
.\cluster\windows\start-cluster.ps1 -Workers 2 -Cores 2 -Memory 2g
python cluster\jobs\cluster_check.py --master spark://127.0.0.1:7077 --executors 2
.\cluster\windows\stop-cluster.ps1
```

Interface do master em http://127.0.0.1:9090, workers a partir da 9091. Logs, pastas de trabalho e PIDs ficam em `%LOCALAPPDATA%\spark-cluster`. Tudo escuta só em 127.0.0.1, nada fica exposto na rede. Precisa do `JAVA_HOME` apontando para Java 17 ou mais novo.

No meu notebook (12 threads, dois workers de 2 núcleos) a verificação registrou os dois executores e dividiu as tarefas entre eles, 7 e 8. Jobs que calculam e coletam funcionam; jobs que gravam parquet ou CSV pelo Spark falham sem o `winutils.exe`, como no modo local.
