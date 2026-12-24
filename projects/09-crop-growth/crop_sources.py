"""Real crop yields (IBGE, PAM table 1612) and monthly climate (NASA POWER) for Rio Grande do Sul and Paraná.

Downloads are cached in data/raw at the repository root. snapshot() writes the
small tables the notebooks and tests read from data/ in this folder.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tslib.sources import cached_get

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"

STATES = {"RS": 43, "PR": 41}
CROPS = {"milho": 2711, "soja": 2713, "trigo": 2716}
YEARS = range(2000, 2025)

SIDRA_URL = ("https://apisidra.ibge.gov.br/values/t/1612/n6/in%20n3%20{state}"
             "/v/{var}/p/{start}-{end}/c81/{crop}")
# 109 planted area (ha), 112 average yield (kg/ha)
SIDRA_VARS = {109: "planted_ha", 112: "yield_kg_ha"}

MESH_URL = ("https://servicodados.ibge.gov.br/api/v3/malhas/estados/{state}"
            "?intrarregiao=municipio&formato=application/vnd.geo%2Bjson&qualidade=minima")

POWER_URL = ("https://power.larc.nasa.gov/api/temporal/monthly/regional?parameters={params}"
             "&community=AG&latitude-min={lat0}&latitude-max={lat1}&longitude-min={lon0}"
             "&longitude-max={lon1}&start={start}&end={end}&format=JSON")
POWER_PARAMS = {"PRECTOTCORR": "rain_mm_day", "T2M": "t_mean", "T2M_MAX": "t_max"}
# bounding boxes on the POWER grid (0.5 x 0.625 degrees), each under the 10-degree limit
BOXES = {"RS": (-34.0, -27.0, -57.5, -49.375), "PR": (-27.0, -22.5, -54.375, -48.125)}


def _sidra_rows(text):
    rows = json.loads(text)[1:]
    return pd.DataFrame({"code": [int(r["D1C"]) for r in rows], "name": [r["D1N"] for r in rows],
                         "year": [int(r["D3N"]) for r in rows], "value": [r["V"] for r in rows]})


def yields(states=STATES, crops=CROPS, years=YEARS):
    """One row per municipality, crop and year with planted area and yield. Missing values dropped."""
    frames = []
    for st, st_code in states.items():
        for crop, crop_code in crops.items():
            parts = []
            for var, col in SIDRA_VARS.items():
                url = SIDRA_URL.format(state=st_code, var=var, start=min(years), end=max(years), crop=crop_code)
                df = _sidra_rows(cached_get(url, f"sidra_1612_{st}_{crop}_{var}.json"))
                parts.append(df.rename(columns={"value": col}).set_index(["code", "name", "year"]))
            df = pd.concat(parts, axis=1).reset_index()
            df["state"], df["crop"] = st, crop
            frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    for col in SIDRA_VARS.values():
        # SIDRA marks missing with "-", "..", "..." or "X"
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["yield_kg_ha", "planted_ha"])
    df = df[(df["yield_kg_ha"] > 0) & (df["planted_ha"] > 0)]
    df["name"] = df["name"].str.replace(r" - (RS|PR)$", "", regex=True)
    return df[["state", "code", "name", "crop", "year", "planted_ha", "yield_kg_ha"]].reset_index(drop=True)


def polygon_centroid(coords):
    """Area-weighted centroid of the outer ring of a GeoJSON polygon (lon, lat)."""
    ring = np.asarray(coords[0], dtype=float)
    x, y = ring[:, 0], ring[:, 1]
    cross = x[:-1] * y[1:] - x[1:] * y[:-1]
    area = cross.sum() / 2
    if abs(area) < 1e-12:
        return float(x.mean()), float(y.mean())
    return float(((x[:-1] + x[1:]) * cross).sum() / (6 * area)), float(((y[:-1] + y[1:]) * cross).sum() / (6 * area))


def centroids(states=STATES):
    rows = []
    for st, st_code in states.items():
        geo = json.loads(cached_get(MESH_URL.format(state=st_code), f"ibge_mesh_{st}.json"))
        for feat in geo["features"]:
            g = feat["geometry"]
            polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
            # the largest piece of a multipolygon
            best = max(polys, key=lambda p: len(p[0]))
            lon, lat = polygon_centroid(best)
            rows.append({"code": int(feat["properties"]["codarea"]), "lon": lon, "lat": lat})
    return pd.DataFrame(rows)


def climate_grid(boxes=BOXES, start=1999, end=2024):
    """Monthly climate on the POWER grid: rain (mm/day), mean and max temperature (C)."""
    frames = []
    for st, (lat0, lat1, lon0, lon1) in boxes.items():
        cols = []
        # the regional endpoint takes one parameter per request
        for param, col in POWER_PARAMS.items():
            url = POWER_URL.format(params=param, lat0=lat0, lat1=lat1, lon0=lon0, lon1=lon1,
                                   start=start, end=end)
            payload = json.loads(cached_get(url, f"power_monthly_{st}_{param}_{start}_{end}.json"))
            rows = []
            for feat in payload["features"]:
                lon, lat = feat["geometry"]["coordinates"][:2]
                values = feat["properties"]["parameter"][param]
                for k, v in values.items():
                    if not k.endswith("13"):  # month 13 is the annual value
                        rows.append((lon, lat, int(k[:4]), int(k[4:]), v))
            cols.append(pd.DataFrame(rows, columns=["lon", "lat", "year", "month", col])
                        .drop_duplicates(["lon", "lat", "year", "month"])
                        .set_index(["lon", "lat", "year", "month"]))
        frames.append(pd.concat(cols, axis=1).reset_index())
    df = pd.concat(frames, ignore_index=True).drop_duplicates(["lon", "lat", "year", "month"])
    return df.replace(-999.0, np.nan)


def nearest_cell(points, grid):
    """Grid cell (lon, lat) closest to each municipality centroid."""
    cells = grid[["lon", "lat"]].drop_duplicates().to_numpy()
    p = points[["lon", "lat"]].to_numpy()
    d = ((p[:, None, :] - cells[None, :, :]) ** 2).sum(axis=2)
    nearest = cells[d.argmin(axis=1)]
    return points.assign(cell_lon=nearest[:, 0], cell_lat=nearest[:, 1])


def snapshot(out=DATA):
    """Write yields.csv.gz, municipalities.csv and climate.csv.gz for the notebooks and the job."""
    out = Path(out)
    y = yields()
    grid = climate_grid()
    muni = nearest_cell(centroids(), grid)
    muni = muni.merge(y[["code", "name", "state"]].drop_duplicates("code"), on="code", how="inner")
    cells = muni[["cell_lon", "cell_lat"]].drop_duplicates()
    grid = grid.merge(cells, left_on=["lon", "lat"], right_on=["cell_lon", "cell_lat"]).drop(columns=["cell_lon", "cell_lat"])
    y.to_csv(out / "yields.csv.gz", index=False, compression="gzip")
    muni[["code", "name", "state", "lon", "lat", "cell_lon", "cell_lat"]].round(4).to_csv(out / "municipalities.csv", index=False)
    grid.to_csv(out / "climate.csv.gz", index=False, compression="gzip")
    return y, muni, grid


if __name__ == "__main__":
    y, muni, grid = snapshot()
    print(len(y), "yield rows,", len(muni), "municipalities,", len(grid), "climate rows")
