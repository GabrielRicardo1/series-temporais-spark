# Anomalias em sensores IoT em tempo real

[English](README.md) · **Português**

Projeto 8 do curso, capítulo 16. O curso lê um histórico de leituras de sensores (temperatura, umidade e pressão) com PySpark, padroniza com `VectorAssembler` e `StandardScaler`, treina no TensorFlow um autoencoder LSTM e salva o modelo e os parâmetros do padronizador. No deploy, o Structured Streaming lê leituras novas de um socket e cada micro-lote passa pelo modelo; a leitura é anomalia quando o erro de reconstrução passa de 0,8. Tudo roda num cluster Spark em Docker.

Refiz o treino e o deploy como jobs que rodam local, no cluster nativo do Windows ou no compose do repositório, olhei o que o modelo faz com uma leitura de cada vez e testei a mesma ideia numa série real de temperatura de máquina, com falhas rotuladas.

Notebooks: [1. o modelo do curso](01_course_model.ipynb) · [2. temperatura de uma máquina industrial](02_machine_temperature.ipynb)

## O que saiu

- O histórico do curso são 100 leituras escritas em 2 milissegundos: sorteios normais independentes, sem diferença entre os nove sensores e sem nenhuma anomalia. Não há série temporal nesses dados.
- Cada leitura entra na LSTM como uma sequência de um passo, então a rede não tem passado para lembrar. São 50 mil parâmetros, sem gargalo, que aprendem a copiar 3 números. O erro de reconstrução acaba medindo a distância da leitura até o centro do treino, e o limiar 0,8 cai entre 4,5 e 6,5 desvios padrão. As três anomalias do curso estão a 22, 157 e 2.126 desvios (umidade de 150%, 180 °C, 1,5 hPa); qualquer régua de distância separa essas leituras.
- Em leituras simuladas, o autoencoder só alarma metade das vezes quando o pico chega a uns 5 desvios (5,5 na pressão). A regra "alguma coluna passa de 4 desvios" é mais sensível, igual para as três colunas e não precisa de treino.
- Na série real (NAB, temperatura de um componente de máquina, uma leitura a cada 5 minutos, 4 anomalias rotuladas), treinando só com a primeira semana: o pipeline do curso como está pega 2 das 4 falhas. A mesma rede com janelas de 3 horas pega as 4 e avisa 18 a 24 horas antes de cada uma, mas com 30 a 44 alarmes falsos em dez semanas. A regra "temperatura abaixo da menor vista no treino" pega as 4 com 5 alarmes falsos, e na falha mais difícil só avisa minutos antes.
- Código de deploy: o curso chama `batch_df.collect()` de novo para cada anomalia, e nada garante que as linhas venham na mesma ordem, então o sensor impresso pode não ser o que disparou. Aqui o lote é coletado uma vez, o limiar vem do treino salvo e o `nc -lk 9999` virou um script Python.

![Alarmes de cada detector ao longo da série da máquina](figures/machine_alarms.png)

![Erro de reconstrução contra a distância da leitura ao centro do treino](figures/error_vs_distance.png)

## Arquivos

| arquivo | conteúdo |
|---|---|
| [iot_anomaly.py](iot_anomaly.py) | leitura dos dados, padronizador no Spark, o autoencoder do curso, erro de reconstrução, janelas deslizantes, eventos de alarme e avaliação por janela rotulada |
| [jobs/train.py](jobs/train.py) | treino: Spark lê e divide os dados e ajusta o padronizador, Keras treina a rede; salva em `output/model` |
| [jobs/deploy.py](jobs/deploy.py) | Structured Streaming lendo de um socket, `foreachBatch` com o modelo salvo |
| [jobs/send.py](jobs/send.py) | serve as leituras no socket (faz o papel do `nc -lk 9999`) |
| [test_iot_anomaly.py](test_iot_anomaly.py) | 13 testes, sem rede |
| [data/](data) | `sensors_course.csv` (o arquivo do curso), `machine_temperature.csv` e os rótulos do NAB |
| [output/](output) | modelo treinado pelo job, eventos de alarme de cada detector e resultados das sementes |
| [figures/](figures) | gráficos usados aqui e nos notebooks |

```
pip install -r requirements.txt -r projects/08-iot-anomaly/requirements.txt
python -m pytest projects/08-iot-anomaly

python projects/08-iot-anomaly/jobs/train.py
python projects/08-iot-anomaly/jobs/send.py          # num terminal
python projects/08-iot-anomaly/jobs/deploy.py        # em outro
```

O docstring de cada job mostra também o `spark-submit` no cluster nativo e o `docker exec` no compose de [cluster/](../../cluster). O treino rodou local e no cluster nativo do Windows. O streaming precisa gravar checkpoint em disco, o que no Windows exige o `winutils.exe`; o teste dele (servidor de socket numa thread, seis leituras, conferência das anomalias) roda só no CI, em Linux.

A série da máquina é do [Numenta Anomaly Benchmark](https://github.com/numenta/NAB) (`realKnownCause/machine_temperature_system_failure.csv`, licença MIT).
