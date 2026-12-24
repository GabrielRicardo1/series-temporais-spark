FROM python:3.11-slim-bookworm AS spark-base

# procps: the Spark sbin scripts call ps
RUN apt-get update \
 && apt-get install -y --no-install-recommends openjdk-17-jre-headless curl procps \
 && rm -rf /var/lib/apt/lists/*

ARG SPARK_VERSION=3.5.6
ENV SPARK_HOME=/opt/spark
RUN mkdir -p ${SPARK_HOME} \
 && curl -fsSL https://archive.apache.org/dist/spark/spark-${SPARK_VERSION}/spark-${SPARK_VERSION}-bin-hadoop3.tgz \
    | tar -xz -C ${SPARK_HOME} --strip-components 1

FROM spark-base

# pyspark comes from SPARK_HOME, so it is not in requirements.txt
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

ENV PATH="${SPARK_HOME}/sbin:${SPARK_HOME}/bin:${PATH}" \
    PYTHONPATH="${SPARK_HOME}/python:${SPARK_HOME}/python/lib/py4j-0.10.9.7-src.zip" \
    PYSPARK_PYTHON=python3 \
    SPARK_NO_DAEMONIZE=true

COPY spark-defaults.conf log4j2.properties ${SPARK_HOME}/conf/
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh && mkdir -p ${SPARK_HOME}/spark-events

WORKDIR ${SPARK_HOME}
ENTRYPOINT ["/entrypoint.sh"]
