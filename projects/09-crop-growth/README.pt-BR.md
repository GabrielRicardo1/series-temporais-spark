# Crescimento de culturas em diferentes condições, com PySpark e LLM

[English](README.md) · **Português**

Projeto 9 do curso, do capítulo 17. O script do curso lê um arquivo fictício com um ano de crescimento diário de milho, soja e trigo em três solos. Ele imprime duas agregações, tira médias de julho por cultura e solo e manda essas médias para o gpt-4o pela API da OpenAI (com a chave escrita no código), perguntando quais temperatura e umidade são ideais para o milho. Roda com spark-submit no cluster Docker do capítulo.

Primeiro testei se o crescimento nesse arquivo depende de alguma coisa. Depois fiz as mesmas perguntas a rendimentos reais: dados municipais do IBGE para o Rio Grande do Sul e o Paraná, de 2000 a 2024, com clima da NASA POWER. Para o modelo de linguagem usei modelos abertos rodando dentro de tarefas do Spark, e não uma API paga. Os fatos são calculados no Spark. Um template ou o modelo transforma esses fatos em texto, e uma checagem procura cada número do texto nos fatos.

Notebooks: [1. base do curso](01_course_data.ipynb) · [2. rendimentos reais](02_real_yields.ipynb) · [3. LLM no Spark](03_llm_on_spark.ipynb)

## O que saiu

- O arquivo do curso tem cara de gerado: temperatura uniforme entre 15 e 35 °C, umidade uniforme entre 30% e 80% e crescimento normal com média 2 e desvio 0,5. Não há memória de um dia para o outro nem estação. Condições e solo explicam menos de 1% do crescimento diário em cada cultura (teste F com p = 0,10, 0,57 e 0,78). A melhor célula de temperatura por umidade de cada cultura fica onde o crescimento embaralhado a põe (p da permutação acima de 0,4 nas três culturas, com 500 embaralhamentos rodados no Spark), e a melhor célula do primeiro semestre fica entre o 10º e o 12º lugar de 20 no segundo. O único termo abaixo de 5% é uma curva em U na umidade do milho, com o menor crescimento perto de 55%. É o contrário de uma umidade ideal, e o p vai a 0,12 com a correção para 12 testes.
- O prompt do curso leva nove médias de julho, todas entre 23,3 e 26,3 °C e entre 51,7% e 60,3%, então nada nele liga as condições ao crescimento. Com esse prompt exato, o Qwen2.5-0.5B-Instruct e o Qwen2.5-1.5B-Instruct respondem que 24,21 °C e 56,17% são ideais para o milho. São as médias de julho da linha com mais crescimento, a do milho em solo arenoso, e a diferença entre solos em julho é ruído (p = 0,14). Todos os números da resposta estão no prompt, então a checagem de números deixa passar. O gpt-4o não foi testado.
- Os rendimentos reais têm o sinal que falta na base do curso. Na soja do Rio Grande do Sul, cada 1 mm/dia a mais de chuva de dezembro a fevereiro acompanha 18% a mais de rendimento (intervalo de 90% de 13 a 24, um ponto por safra em 25 safras). Cada 1 °C a mais na máxima acompanha 11% a menos. Os verões secos são também os quentes (r = -0,76), então é uma seca vista duas vezes, e não dois efeitos que se somam. No Paraná a soja responde menos da metade (8%). Comparando municípios da mesma safra, os que tiveram menos chuva perdem mais em 20 de 25 safras. O trigo gaúcho perde cerca de 5% por 1 mm/dia de chuva em setembro e outubro. O milho do Paraná é na maior parte segunda safra, plantada depois da soja, e não responde à janela de verão.
- Estimativa durante a safra, um ano por vez de 2013 a 2024, usando só os anos anteriores: na soja gaúcha, tendência mais clima de dezembro a fevereiro erra o rendimento estadual em 17% em média. A tendência sozinha erra 28% e repetir o ano anterior, 31%. O ganho vem das secas (2020: de 72% para 32%; 2022: de 112% para 52%; 2023: de 46% para 2%). No verão chuvoso de 2016 o efeito linear da chuva passa do ponto (de 13% para 24%). O clima também ajuda no milho e no trigo gaúchos (de 29% para 18% e de 32% para 25%). No Paraná não ajuda (12,4% contra 11,8% na soja).
- Texto: o template escreveu 18 notas em duas rodadas sem nenhum número fora dos fatos. O Qwen2.5-0.5B errou o sentido de algum número em 17 das 18 notas dele, nove a partir dos fatos crus e nove reescrevendo a nota do template para um produtor; a única certa copia o rascunho quase palavra por palavra. O R² de 0,985% virou "rendição de 98,5%", a seca de 2005 virou "o ano mais chuvoso" e o teto de um intervalo da chuva virou efeito da temperatura. A checagem de números acusou 4 das 18. Fatos calculados antes e checagem de números são necessários, mas não tornam certo o texto de um modelo.

![Rendimento da soja contra a chuva de dezembro a fevereiro, um ponto por safra, Rio Grande do Sul e Paraná](figures/rain_vs_soy.png)

![Melhor célula de cada cultura contra 500 embaralhamentos do crescimento, base do curso](figures/course_permutation.png)

## Spark

- `crop_growth.py` lê o arquivo do curso com esquema explícito (o curso lê todas as colunas como texto e depende da conversão implícita). A regressão roda no Spark ML. O teste de permutação replica a tabela 500 vezes, com uma ordem aleatória por cópia, dentro do Spark.
- Base real: 57.637 linhas de município, cultura e ano juntadas ao clima mensal numa grade de 0,5°. A remoção da tendência é um `applyInPandas` por município e cultura. O backtest são dois: a tendência ajustada no passado de cada origem e depois uma regressão do clima por estado, cultura e origem.
- `crop_notes.write_notes` cria o redator dentro de cada tarefa do `mapInPandas`, então com um modelo cada executor carrega sua cópia e só o texto volta ao driver. Com o Qwen2.5-0.5B são 2 GB por tarefa, e cada nota levou de 30 a 80 s de CPU aqui.
- As UDFs de pandas usam os módulos deste projeto e o `tslib`, que os workers não têm no caminho. `shipped_by_value()` registra esses módulos no cloudpickle enquanto as UDFs são definidas e desfaz o registro depois.

## Arquivos

| arquivo | conteúdo |
|---|---|
| [crop_growth.py](crop_growth.py) | pipeline do curso, regressão, tabela de células e permutação, anomalias de clima, remoção da tendência, efeitos por ano e dentro do ano, backtest |
| [crop_notes.py](crop_notes.py) | fatos, `TemplateWriter`, `HFWriter` (transformers, local), `ChatAPIWriter` (endpoint compatível com a OpenAI por `LLM_BASE_URL` e `LLM_MODEL`, desligado por padrão e sem uso aqui), a checagem de números, as notas dentro do Spark |
| [crop_sources.py](crop_sources.py) | download da tabela 1612 do SIDRA, da malha municipal do IBGE e do clima mensal da NASA POWER, e o retrato em `data/` |
| [jobs/crop_report.py](jobs/crop_report.py) | a análise inteira como uma aplicação Spark, com as notas do template |
| [jobs/llm_notes.py](jobs/llm_notes.py) | o prompt do curso e as notas com um modelo do Hugging Face dentro de tarefas do Spark |
| [test_crop_growth.py](test_crop_growth.py) | 19 testes, sem rede e sem modelo |
| [data/](data) | `course_dataset.csv` (o arquivo do curso), `yields.csv.gz`, `municipalities.csv`, `climate.csv.gz` |
| [output/](output) | resultados dos dois jobs, as respostas dos modelos e minha revisão de cada nota (`review_*.csv`) |

```
python -m pytest projects/09-crop-growth
python projects/09-crop-growth/jobs/crop_report.py
docker exec spark-master spark-submit projects/09-crop-growth/jobs/crop_report.py --out /opt/spark/output/09-crop-growth

pip install -r projects/09-crop-growth/requirements-llm.txt
python projects/09-crop-growth/jobs/llm_notes.py --model Qwen/Qwen2.5-0.5B-Instruct
```

O job do relatório levou 11 minutos em `local[3]` num notebook compartilhado. Com `local[*]` nesta máquina, os workers Python estouraram o tempo de conexão com a JVM. `crop_sources.py` atualiza os dados (umas 30 requisições). O job do modelo lê o `output/facts.json` do job do relatório.
