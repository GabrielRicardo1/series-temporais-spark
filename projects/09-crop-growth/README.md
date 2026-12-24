# Crop growth under different conditions, with PySpark and an LLM

**English** · [Português](README.pt-BR.md)

Project 9 of the course, from chapter 17. The course script reads a synthetic file with one year of daily growth for maize, soybean and wheat in three soils. It prints two aggregations, averages July by crop and soil, and sends those averages to gpt-4o through the OpenAI API (with the key written in the code), asking which temperature and humidity are ideal for maize. It runs with spark-submit on the chapter's Docker cluster.

First I tested whether growth in that file depends on anything. Then I asked the same questions of real yields: IBGE municipal data for Rio Grande do Sul and Paraná, 2000 to 2024, with NASA POWER climate. For the language model I used open models run inside Spark tasks, not a paid API. Facts are computed in Spark. A template or the model turns them into text, and a check looks for every number of the text in the facts.

Notebooks (in Portuguese): [1. course data](01_course_data.ipynb) · [2. real yields](02_real_yields.ipynb) · [3. LLM on Spark](03_llm_on_spark.ipynb)

## What came out

- The course file looks generated: temperature is uniform between 15 and 35 °C, humidity uniform between 30% and 80%, and growth normal with mean 2 and standard deviation 0.5. There is no memory from one day to the next and no season. Conditions and soil explain under 1% of daily growth for each crop (F test p = 0.10, 0.57 and 0.78). The best temperature × humidity cell of each crop sits where shuffled growth puts it (permutation p above 0.4 for all three crops, 500 shuffles run in Spark), and the best cell of the first half-year ranks 10th to 12th of 20 in the second. The only term under 5% is a U shape in maize humidity, with the lowest growth near 55%. That is the opposite of an ideal humidity, and it gives p = 0.12 after correcting for 12 tests.
- The course prompt holds nine July averages, all between 23.3 and 26.3 °C and 51.7% and 60.3%, so nothing in it links conditions to growth. Given that exact prompt, Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct both answer that 24.21 °C and 56.17% are ideal for maize. Those are the July averages of the row with the most growth, maize in sandy soil, and the gap between soils in July is noise (p = 0.14). Every number of the answer is in the prompt, so the number check lets it through. gpt-4o was not tested.
- Real yields have the signal the course data lacks. For soybean in Rio Grande do Sul, each extra mm/day of December to February rain goes with 18% more yield (90% interval 13 to 24, one point per season over 25 seasons). Each extra °C of maximum temperature goes with 11% less. Dry summers are also the hot ones (r = -0.76), so these are one drought seen twice, not two effects that add up. In Paraná soybean responds less than half as much (8%). Comparing municipalities within the same season, the ones with less rain lose more in 20 of 25 seasons. Wheat in Rio Grande do Sul loses about 5% per mm/day of September and October rain. Maize in Paraná is mostly the second crop, sown after soybean, and does not respond to the summer window.
- In-season estimate, one year at a time from 2013 to 2024 using only earlier years: for Rio Grande do Sul soybean, trend plus December to February climate misses the state yield by 17% on average. The trend alone misses by 28% and repeating last year by 31%. The gain comes from the droughts (2020: 72% to 32%; 2022: 112% to 52%; 2023: 46% to 2%). In the wet summer of 2016 the linear rain effect overshoots (13% to 24%). Climate also helps maize and wheat in Rio Grande do Sul (29% to 18%, 32% to 25%). In Paraná it does not (12.4% against 11.8% for soybean).
- Text: the template wrote 18 notes over two runs with no number outside the facts. Qwen2.5-0.5B got the meaning of some number wrong in 17 of its 18 notes, nine from the raw facts and nine rewriting the template note for a farmer; the one right note copies the draft almost word for word. The R² of 0.985% became a "yield of 98.5%", the 2005 drought became "the rainiest year" and the upper bound of a rain interval became a temperature effect. The number check flagged 4 of the 18. Pre-computed facts and a number check are needed, but they do not make a model's text right.

![Soybean yield against December to February rain, one point per season, Rio Grande do Sul and Paraná](figures/rain_vs_soy.png)

![Best cell of each crop against 500 shuffles of growth, course data](figures/course_permutation.png)

## Spark

- `crop_growth.py` reads the course file with an explicit schema (the course reads every column as a string and relies on implicit casts). The regression runs in Spark ML. The permutation test replicates the table 500 times with a random order per copy, inside Spark.
- Real data: 57,637 municipality, crop and year rows joined with monthly climate on a 0.5° grid. Detrending is one `applyInPandas` per municipality and crop. The backtest is two: the trend fitted on each origin's past, then a pooled climate regression per state, crop and origin.
- `crop_notes.write_notes` builds the writer inside each `mapInPandas` task, so with a model each executor loads its own copy and only text comes back to the driver. With Qwen2.5-0.5B that is 2 GB per task, and each note took 30 to 80 s of CPU here.
- The pandas UDFs pull in this project's modules and `tslib`, which the workers do not have on their path. `shipped_by_value()` registers them with cloudpickle while the UDFs are defined and undoes it afterwards.

## Files

| file | contents |
|---|---|
| [crop_growth.py](crop_growth.py) | course pipeline, regression, cell table and permutation test, climate anomalies, detrending, year-level and within-year effects, backtest |
| [crop_notes.py](crop_notes.py) | facts, `TemplateWriter`, `HFWriter` (transformers, local), `ChatAPIWriter` (OpenAI-compatible endpoint from `LLM_BASE_URL` and `LLM_MODEL`, off by default and unused here), the number check, notes inside Spark tasks |
| [crop_sources.py](crop_sources.py) | download of SIDRA table 1612, the IBGE municipal mesh and NASA POWER monthly climate, and the snapshot in `data/` |
| [jobs/crop_report.py](jobs/crop_report.py) | the whole analysis as one Spark application, with template notes |
| [jobs/llm_notes.py](jobs/llm_notes.py) | the course prompt and the notes with a Hugging Face model inside Spark tasks |
| [test_crop_growth.py](test_crop_growth.py) | 19 tests, no network and no model |
| [data/](data) | `course_dataset.csv` (the course file), `yields.csv.gz`, `municipalities.csv`, `climate.csv.gz` |
| [output/](output) | results of both jobs, the model answers and my review of each note (`review_*.csv`) |

```
python -m pytest projects/09-crop-growth
python projects/09-crop-growth/jobs/crop_report.py
docker exec spark-master spark-submit projects/09-crop-growth/jobs/crop_report.py --out /opt/spark/output/09-crop-growth

pip install -r projects/09-crop-growth/requirements-llm.txt
python projects/09-crop-growth/jobs/llm_notes.py --model Qwen/Qwen2.5-0.5B-Instruct
```

The report job took 11 minutes on `local[3]` on a shared laptop. With `local[*]` on this machine, the Python workers timed out connecting back to the JVM. `crop_sources.py` refreshes the data (about 30 requests). The model job reads `output/facts.json` from the report job.
