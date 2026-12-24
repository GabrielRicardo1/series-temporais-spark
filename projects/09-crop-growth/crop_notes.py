"""Short notes written from facts computed in Spark, and a check that every number in a note comes from them.

A writer is any object with name and write(facts) -> str.
TemplateWriter needs no model and is the default. HFWriter runs an open model
from Hugging Face on the machine (the notebook uses Qwen2.5-1.5B-Instruct).
ChatAPIWriter posts to an OpenAI-compatible endpoint set by environment
variables; nothing in the repository calls it.
"""
import json
import os
import re
import time

import pandas as pd

from crop_growth import CROP_LABEL, br, shipped_by_value

SYSTEM = ("Você é um analista de dados agrícolas. Escreva em português do Brasil um parágrafo curto sobre a "
          "cultura descrita. Use apenas os números informados, sem calcular outros. Se os dados não mostram "
          "efeito das condições, diga isso e não recomende faixa ideal de temperatura ou umidade.")

STATE_NAME = {"RS": "Rio Grande do Sul", "PR": "Paraná"}


REWRITE = ("Reescreva o texto abaixo em português do Brasil para um produtor rural, num parágrafo curto e claro. "
           "Não acrescente números, faixas ou recomendações que não estejam no texto.")


def build_rewrite_messages(draft):
    return [{"role": "system", "content": REWRITE}, {"role": "user", "content": draft}]


def build_messages(facts, system=SYSTEM):
    lines = [f"{k}: {round(v, 3) if isinstance(v, float) else v}" for k, v in facts.items() if v is not None]
    return [{"role": "system", "content": system}, {"role": "user", "content": "\n".join(lines)}]


def _p(p):
    return "p < 0,001" if p < 0.001 else f"p = {br(p, 3)}"


class TemplateWriter:
    """Deterministic note built only from the facts."""

    name = "template"

    def write(self, f):
        if f["kind"] == "course":
            return self._course(f)
        return self._real(f)

    def _course(self, f):
        crop = CROP_LABEL[f["crop"]]
        return (
            f"{crop}, base do curso: {br(f['days'], 0)} dias em três solos. Temperatura, umidade e solo explicam "
            f"{br(f['r2_pct'], 1)}% da variação do crescimento diário ({_p(f['f_p'])}). No ano todo, a melhor faixa "
            f"de temperatura e umidade cresce {br(f['best_gap'], 2)} cm/dia acima da média da cultura, e em 95% das "
            f"tabelas com o crescimento embaralhado a melhor faixa chega a {br(f['null_p95'], 2)} ({_p(f['perm_p'])}). "
            f"A melhor faixa do primeiro semestre ({f['best_cell']}) fica em {f['second_rank']}º lugar entre "
            f"{f['cells']} no segundo. "
            "Esses dados não sustentam uma temperatura ou umidade ideal."
        )

    def _real(self, f):
        crop, state = CROP_LABEL[f["crop"]].lower(), STATE_NAME[f["state"]]
        rain = (f"Cada 1 mm/dia a mais de chuva em {f['window']} acompanha {br(f['rain_pct'], 1)}% de rendimento "
                f"(intervalo de 90%: {br(f['rain_lo'], 1)} a {br(f['rain_hi'], 1)})")
        tmax = (f"e cada 1 °C a mais na máxima, {br(f['tmax_pct'], 1)}% "
                f"({br(f['tmax_lo'], 1)} a {br(f['tmax_hi'], 1)}).")
        worst = (f"O pior ano foi {f['worst_year']}, {br(f['worst_pct'], 0)}% abaixo da tendência, com "
                 f"{br(f['worst_rain_anom'], 1)} mm/dia de chuva em relação à média.")
        skill = (f"Estimando o rendimento estadual um ano por vez de {f['first_origin']} a {f['last_origin']}, "
                 f"tendência mais clima erra {br(f['mape_climate'], 1)}% em média contra {br(f['mape_trend'], 1)}% "
                 f"só da tendência, e é melhor em {f['climate_wins']} de {f['origins']} anos.")
        return f"{state}, {crop}, {f['years']} safras de {f['municipalities']} municípios. {rain} {tmax} {worst} {skill}"


class HFWriter:
    """An instruction model from Hugging Face run locally with transformers, greedy decoding.

    mode="facts" sends the facts as key: value lines; mode="rewrite" sends the
    TemplateWriter note and asks for a plainer version of it.
    """

    def __init__(self, model="Qwen/Qwen2.5-0.5B-Instruct", max_new_tokens=220, dtype="float32", threads=None,
                 mode="facts"):
        self.model_id, self.max_new_tokens, self.dtype, self.threads = model, max_new_tokens, dtype, threads
        self.mode, self.name = mode, model
        self._tok = self._model = None

    def _load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if self.threads:
            torch.set_num_threads(self.threads)
        self._tok = AutoTokenizer.from_pretrained(self.model_id)
        self._model = AutoModelForCausalLM.from_pretrained(self.model_id, dtype=getattr(torch, self.dtype))
        self._model.eval()

    def chat(self, messages):
        import torch

        if self._model is None:
            self._load()
        ids = self._tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                            return_dict=True)
        with torch.no_grad():
            out = self._model.generate(**ids, max_new_tokens=self.max_new_tokens, do_sample=False)
        return self._tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    def write(self, facts):
        if self.mode == "rewrite":
            return self.chat(build_rewrite_messages(TemplateWriter().write(facts)))
        return self.chat(build_messages(facts))


class ChatAPIWriter:
    """OpenAI-compatible /chat/completions endpoint. Off unless LLM_BASE_URL and LLM_MODEL are set."""

    def __init__(self, base_url=None, model=None, api_key=None, timeout=120):
        self.base_url = base_url or os.environ.get("LLM_BASE_URL")
        self.model = model or os.environ.get("LLM_MODEL")
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "")
        if not (self.base_url and self.model):
            raise RuntimeError("set LLM_BASE_URL and LLM_MODEL to use an API model")
        self.timeout, self.name = timeout, self.model

    def chat(self, messages):
        import requests

        resp = requests.post(f"{self.base_url.rstrip('/')}/chat/completions", timeout=self.timeout,
                             headers={"Authorization": f"Bearer {self.api_key}"},
                             json={"model": self.model, "messages": messages, "temperature": 0})
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()

    def write(self, facts):
        return self.chat(build_messages(facts))


def make_writer(spec):
    """Writer from a plain dict, so a Spark task can build its own copy."""
    spec = dict(spec)
    kind = spec.pop("kind", "template")
    return {"template": TemplateWriter, "hf": HFWriter, "api": ChatAPIWriter}[kind](**spec)


# ---------------------------------------------------------------- number check

LIST_MARKER_RE = re.compile(r"(?m)^\s*\d+[.)]\s")
NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")
ORDINAL_RE = re.compile(r"(\d+)\s*[ºª°](?!\s*C)")


def _readings(token):
    """Possible values of a token written in pt-BR or en style, with their decimals."""
    out = set()
    for thousands, decimal in ((".", ","), (",", ".")):
        t = token.replace(thousands, "")
        if t.count(decimal) > 1:
            continue
        t = t.replace(decimal, ".")
        try:
            out.add((float(t), len(t.split(".")[1]) if "." in t else 0))
        except ValueError:
            pass
    return out


def allowed_values(facts):
    numbers = set()
    for v in facts.values():
        if isinstance(v, bool) or v is None:
            continue
        if isinstance(v, (int, float)):
            numbers.update({float(v), abs(float(v))})
        elif isinstance(v, str):
            for tok in NUMBER_RE.findall(v):
                numbers.update(x for x, _ in _readings(tok))
    return numbers


def _supported(token, numbers):
    for value, decimals in _readings(token):
        tol = 0.5 * 10 ** -decimals + 1e-9
        if any(abs(value - a) <= tol for a in numbers):
            return True
    return False


def unsupported(text, facts, free=(1, 90, 95)):
    """Numbers in text that are not a value (or a rounding of one) in facts.

    `free` holds numbers the templates use as fixed wording (1 mm/dia, 1 °C,
    the 90% and 95% levels).
    """
    numbers = allowed_values(facts) | {float(x) for x in free}
    rest = LIST_MARKER_RE.sub(" ", text)
    return [tok for tok in NUMBER_RE.findall(rest) if not _supported(tok, numbers)]


# ---------------------------------------------------------------- notes on Spark

def _note_partition(spec):
    def run(batches):
        writer = None
        for pdf in batches:
            if writer is None:
                writer = make_writer(spec)
            notes, secs, bad = [], [], []
            for raw in pdf["facts"]:
                f = json.loads(raw)
                t = time.perf_counter()
                text = writer.write(f)
                secs.append(time.perf_counter() - t)
                notes.append(text)
                bad.append("; ".join(unsupported(text, f)))
            yield pdf.assign(writer=writer.name, note=notes, seconds=secs, unsupported=bad)
    return run


def write_notes(spark, facts, spec=None, partitions=None):
    """One note per facts dict, written inside Spark tasks.

    Each task builds its own writer, so with HFWriter the model is loaded once
    per task on the executor, next to the data, and the driver only collects text.
    """
    spec = spec or {"kind": "template"}
    rows = [(f.get("state", ""), f["crop"], f["kind"], json.dumps(f, ensure_ascii=False)) for f in facts]
    df = spark.createDataFrame(rows, "state string, crop string, kind string, facts string")
    df = df.repartition(partitions or 1)
    schema = "state string, crop string, kind string, facts string, writer string, note string, seconds double, unsupported string"
    with shipped_by_value():
        mapped = df.mapInPandas(_note_partition(spec), schema=schema)
    out = mapped.toPandas()
    return out.sort_values(["kind", "state", "crop"]).reset_index(drop=True)


def notes_table(notes):
    return notes.assign(n_unsupported=notes["unsupported"].str.split("; ").map(lambda x: len([t for t in x if t])))


# ---------------------------------------------------------------- facts

def course_facts(regression, perm, split, days):
    """best_gap and null_p95 are for the best cell of the whole year; best_cell is the best of January to June."""
    out = []
    for crop in regression["cultura"]:
        r = regression.set_index("cultura").loc[crop]
        p = perm.set_index("cultura").loc[crop]
        s = split.set_index("cultura").loc[crop]
        out.append({"kind": "course", "crop": crop, "days": int(days[crop]), "r2_pct": 100 * r["r2"],
                    "f_p": float(r["f_p"]), "best_cell": s["cell"], "best_gap": float(p["gap"]),
                    "null_p95": float(p["null_p95"]), "perm_p": float(p["p"]),
                    "second_rank": int(s["second_rank"]), "cells": int(s["cells"])})
    return out


def real_facts(effects, scores, municipalities, windows):
    out = []
    sc = scores.set_index(["state", "crop"])
    for r in effects.itertuples():
        s = sc.loc[(r.state, r.crop)]
        out.append({"kind": "real", "state": r.state, "crop": r.crop, "window": windows[r.crop],
                    "years": int(r.years), "municipalities": int(municipalities[(r.state, r.crop)]),
                    "rain_pct": r.rain_pct, "rain_lo": r.rain_lo, "rain_hi": r.rain_hi,
                    "tmax_pct": r.tmax_pct, "tmax_lo": r.tmax_lo, "tmax_hi": r.tmax_hi,
                    "worst_year": int(r.worst_year), "worst_pct": abs(r.worst_pct),
                    "worst_rain_anom": r.worst_rain_anom,
                    "first_origin": int(s["first_origin"]), "last_origin": int(s["last_origin"]),
                    "origins": int(s["origins"]), "mape_trend": s["mape_trend"],
                    "mape_climate": s["mape_climate"], "climate_wins": int(s["climate_wins"])})
    return out


def facts_frame(facts):
    return pd.DataFrame(facts)
