"""Public series used in place of (or next to) the course datasets, cached under data/raw."""
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
HEADERS = {"User-Agent": "series-temporais-study/0.1"}

ONS_LOAD_URL = ("https://ons-aws-prod-opendata.s3.amazonaws.com/dataset/"
                "carga_energia_di/CARGA_ENERGIA_{year}.csv")
PAGEVIEWS_URL = ("https://wikimedia.org/api/rest_v1/metrics/pageviews/aggregate/"
                 "{project}/all-access/user/daily/{start}/{end}")


def cached_get(url, name, refresh=False):
    path = RAW / name
    if path.exists() and not refresh:
        return path.read_text(encoding="utf-8")
    resp = requests.get(url, headers=HEADERS, timeout=60)
    resp.raise_for_status()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(resp.text, encoding="utf-8")
    return resp.text


def parse_ons_load(text):
    df = pd.read_csv(StringIO(text), sep=";")
    df = df.rename(columns={"id_subsistema": "subsystem", "din_instante": "date",
                            "val_cargaenergiamwmed": "load_mwavg"})
    df["date"] = pd.to_datetime(df["date"])
    return df.pivot(index="date", columns="subsystem", values="load_mwavg").sort_index()


def ons_daily_load(years):
    """Daily average load (MWavg) per ONS subsystem, one column per subsystem."""
    frames = [parse_ons_load(cached_get(ONS_LOAD_URL.format(year=y), f"ons_load_{y}.csv"))
              for y in years]
    return pd.concat(frames).sort_index()


def parse_pageviews(payload):
    items = payload["items"]
    idx = pd.to_datetime([i["timestamp"][:8] for i in items], format="%Y%m%d")
    return pd.Series([i["views"] for i in items], index=idx, name="views")


def wikipedia_pageviews(project, start, end):
    """Daily human pageviews of a Wikimedia project, e.g. pt.wikipedia, between YYYYMMDD dates."""
    import json

    url = PAGEVIEWS_URL.format(project=project, start=start, end=end)
    text = cached_get(url, f"pageviews_{project}_{start}_{end}.json")
    return parse_pageviews(json.loads(text))
