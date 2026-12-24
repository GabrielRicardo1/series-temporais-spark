# Séries temporais e real-time analytics com Spark

[English](README.md) · **Português**

Anotações e projetos do curso Modelagem de Séries Temporais e Real-Time Analytics com Apache Spark e Databricks, um dos seis da Formação Cientista de Dados 4.0 da Data Science Academy.

Todo modelo é comparado com a previsão ingênua e a ingênua sazonal e avaliado só em dados posteriores à origem da previsão (janela expansiva, nunca sorteando linhas). O que é comum a todos os projetos fica em [`tslib`](tslib): métricas (MAE, RMSE, sMAPE, MASE), referências e o laço de backtest. Quando a base do curso é sintética ou pouco clara, o projeto roda também numa série pública (carga de energia do ONS, acessos da Wikimedia, cotações da B3). O texto dos notebooks e os gráficos estão em português; código, nomes de arquivo e comentários, em inglês.

## Projetos

| # | projeto | técnicas | o que saiu dele |
|---|---|---|---|

## Cluster Spark local

Em [cluster/](cluster) está o cluster standalone multinó do capítulo 8, com Docker Compose (master, workers, history server; testado no CI) e uma versão em PowerShell que sobe a mesma topologia direto no Windows.

## Como rodar

```
python -m venv .venv
.venv\Scripts\activate           # Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest
jupyter lab
```

O PySpark precisa de Java 17 ou mais novo. No Windows, o Spark não grava arquivos (parquet, checkpoints, streaming) sem o `winutils.exe` em `HADOOP_HOME`; os testes que gravam são pulados lá e rodam no CI, em Linux.
