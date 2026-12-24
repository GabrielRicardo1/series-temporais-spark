import json

import numpy as np
import pandas as pd
import pytest

import crop_growth as cg
import crop_sources as cs
import crop_notes as iw


def test_course_file_is_one_year_per_crop_and_soil():
    df = pd.read_csv(cg.COURSE_CSV, parse_dates=["data"])
    assert len(df) == 3285
    counts = df.groupby(["cultura", "solo"]).size()
    assert len(counts) == 9 and (counts == 365).all()
    assert df["temperatura"].between(15, 35).all() and df["umidade"].between(30, 80).all()


def test_course_growth_does_not_follow_conditions():
    df = pd.read_csv(cg.COURSE_CSV)
    r = df[["temperatura", "umidade", "crescimento"]].corr()["crescimento"]
    assert abs(r["temperatura"]) < 0.05 and abs(r["umidade"]) < 0.05


def test_real_snapshot_covers_both_states_and_crops():
    y = pd.read_csv(cg.DATA / "yields.csv.gz")
    assert set(y["state"]) == {"RS", "PR"} and set(y["crop"]) == set(cs.CROPS)
    assert y["year"].min() == 2000 and y["year"].max() == 2024
    m = pd.read_csv(cg.DATA / "municipalities.csv")
    assert set(y["code"]) <= set(m["code"])
    c = pd.read_csv(cg.DATA / "climate.csv.gz")
    cells = set(zip(c["lon"], c["lat"]))
    assert set(zip(m["cell_lon"], m["cell_lat"])) <= cells
    assert c.groupby(["lon", "lat"]).size().eq(26 * 12).all()


def test_polygon_centroid_of_a_square():
    square = [[[0, 0], [2, 0], [2, 2], [0, 2], [0, 0]]]
    assert cs.polygon_centroid(square) == pytest.approx((1.0, 1.0))


def test_nearest_cell():
    grid = pd.DataFrame({"lon": [-50.0, -50.625], "lat": [-30.0, -30.0]})
    pts = pd.DataFrame({"lon": [-50.1, -50.6], "lat": [-30.2, -29.9]})
    out = cs.nearest_cell(pts, grid)
    assert out["cell_lon"].tolist() == [-50.0, -50.625]


def test_trend_residuals_remove_a_linear_trend():
    years = np.arange(2000, 2015)
    pdf = pd.DataFrame({"year": years, "log_yield": 7 + 0.02 * (years - 2000)})
    out = cg._trend_residuals(pdf)
    assert np.allclose(out["anom"], 0, atol=1e-9)
    assert cg._trend_residuals(pdf.head(5)).empty


def test_backtest_trend_uses_only_past_years():
    years = np.arange(2000, 2014)
    ly = 7 + 0.02 * (years - 2000)
    ly[-1] = 5.0                      # a collapse in the origin year must not move the trend
    pdf = pd.DataFrame({"year": years, "log_yield": ly, "origin": 2013})
    out = cg._fit_predict_trend(pdf)
    now = out[out.year == 2013].iloc[0]
    assert now["trend"] == pytest.approx(7 + 0.02 * 13)
    assert now["last"] == pytest.approx(7 + 0.02 * 12)


def test_climate_step_recovers_a_rain_effect():
    rng = np.random.default_rng(0)
    n = 400
    rain, tmax = rng.normal(0, 1, n), rng.normal(0, 1, n)
    past = pd.DataFrame({"year": 2005, "origin": 2013, "rain_anom": rain, "tmax_anom": tmax, "trend": 7.0})
    past["log_yield"] = 7 + 0.15 * rain + rng.normal(0, 0.01, n)
    now = pd.DataFrame({"year": [2013], "origin": [2013], "rain_anom": [-2.0], "tmax_anom": [0.0],
                        "trend": [7.0], "log_yield": [np.nan]})
    out = cg._climate_step(pd.concat([past, now]))
    assert out["b_rain"].iloc[0] == pytest.approx(0.15, abs=0.01)
    assert out["climate"].iloc[0] == pytest.approx(7 - 0.3, abs=0.02)


def test_backtest_scores_weight_by_area():
    pred = pd.DataFrame({"state": "RS", "crop": "soja", "origin": 2020, "code": [1, 2],
                         "planted_ha": [3.0, 1.0], "yield_kg_ha": [1000.0, 2000.0],
                         "naive": [1000.0, 2000.0], "trend": [2000.0, 2000.0], "climate": [1250.0, 2000.0]})
    per_year, summary = cg.backtest_scores(pred)
    row = per_year.iloc[0]
    assert row["actual"] == pytest.approx(1250)
    assert row["ape_naive"] == pytest.approx(0)
    assert row["ape_trend"] == pytest.approx(60)
    assert summary["climate_wins"].iloc[0] == 1


FACTS_COURSE = {"kind": "course", "crop": "milho", "days": 1095, "r2_pct": 0.985, "f_p": 0.0952,
                "best_cell": "25-30 °C, 30-40%", "best_gap": 0.105, "null_p95": 0.183, "perm_p": 0.657,
                "second_rank": 12, "cells": 20}
FACTS_REAL = {"kind": "real", "state": "RS", "crop": "soja", "window": "dez-fev", "years": 25,
              "municipalities": 454, "rain_pct": 18.41, "rain_lo": 12.64, "rain_hi": 24.19,
              "tmax_pct": -11.31, "tmax_lo": -16.63, "tmax_hi": -6.0, "worst_year": 2005, "worst_pct": 68.28,
              "worst_rain_anom": -2.7, "first_origin": 2013, "last_origin": 2024, "origins": 12,
              "mape_trend": 28.19, "mape_climate": 17.43, "climate_wins": 6}


@pytest.mark.parametrize("facts", [FACTS_COURSE, FACTS_REAL])
def test_template_notes_use_only_their_facts(facts):
    text = iw.TemplateWriter().write(facts)
    assert iw.unsupported(text, facts) == []


def test_check_flags_a_number_that_is_not_in_the_facts():
    text = "A temperatura ideal para o milho fica entre 25 e 30 °C, com umidade de 60 a 70%."
    assert iw.unsupported(text, FACTS_COURSE) == ["60", "70"]


def test_check_accepts_roundings_in_both_styles():
    assert iw.unsupported("perto de 18,4% e de 12.6", FACTS_REAL) == []
    assert iw.unsupported("perto de 18,5%", FACTS_REAL) == ["18,5"]


def test_course_prompt_matches_the_course_text():
    stats = pd.DataFrame({"cultura": ["milho"], "solo": ["arenoso"], "media_temperatura": [24.2079],
                          "media_umidade": [56.1673], "media_crescimento": [2.04716]})
    p = cg.course_prompt(stats)
    assert "Cultura: milho, Solo: arenoso, Média de Temperatura: 24.21°C, Média de Umidade: 56.17%, " \
           "Média de Crescimento: 2.05 cm/dia" in p
    assert p.strip().endswith(cg.COURSE_QUESTION)


def test_api_writer_stays_off_without_configuration(monkeypatch):
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.delenv("LLM_MODEL", raising=False)
    with pytest.raises(RuntimeError):
        iw.ChatAPIWriter()


@pytest.mark.spark
def test_course_pipeline_on_spark(spark):
    df = cg.load_course(spark)
    by_crop, by_soil = cg.course_aggregates(df)
    assert by_crop.set_index("cultura")["crescimento_acumulado"].round(1).to_dict() == \
        {"milho": 2178.1, "soja": 2229.8, "trigo": 2203.5}
    stats = cg.course_july_stats(df)
    assert len(stats) == 9 and (stats["dias"] == 31).all()
    raw = cg.load_course(spark, typed=False)
    assert dict(raw.dtypes)["crescimento"] == "string"
    reg = cg.course_regression(df)
    assert (reg["r2"] < 0.02).all()


@pytest.mark.spark
def test_permutation_runs_on_spark(spark):
    df = cg.load_course(spark)
    perm, null = cg.best_cell_permutation(spark, df, n_perm=20)
    assert len(perm) == 3 and len(null) == 60
    assert (perm["p"] > 0.05).all()


@pytest.mark.spark
def test_notes_are_written_inside_spark_tasks(spark):
    notes = iw.notes_table(iw.write_notes(spark, [FACTS_COURSE, FACTS_REAL], partitions=2))
    assert len(notes) == 2 and set(notes["writer"]) == {"template"}
    assert notes["n_unsupported"].sum() == 0
    assert json.loads(notes["facts"].iloc[0])["crop"] in {"milho", "soja"}


@pytest.mark.spark
def test_report_job_end_to_end(spark, tmp_path):
    import sys

    sys.path.insert(0, str(cg.HERE / "jobs"))
    import crop_report

    out = crop_report.main(["--out", str(tmp_path), "--permutations", "20", "--origins", "2023", "2024"], spark=spark)
    assert len(out["notes"]) == 9 and out["notes"]["n_unsupported"].sum() == 0
    assert set(out["scores"]["origins"]) == {2}
    rs_soy = out["effects"].set_index(["state", "crop"]).loc[("RS", "soja")]
    assert rs_soy["rain_lo"] > 0
    assert (tmp_path / "notes_template.csv").exists() and (tmp_path / "course_prompt.txt").exists()
