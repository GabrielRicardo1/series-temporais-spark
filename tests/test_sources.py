from tslib.sources import parse_ons_load, parse_pageviews

ONS_SAMPLE = """id_subsistema;nom_subsistema;din_instante;val_cargaenergiamwmed
N;Norte;2024-01-01;6532.98604167
NE;Nordeste;2024-01-01;11658.74008333
N;Norte;2024-01-02;6600.5
NE;Nordeste;2024-01-02;11700.0
"""


def test_parse_ons_load_pivots_by_subsystem():
    df = parse_ons_load(ONS_SAMPLE)
    assert list(df.columns) == ["N", "NE"]
    assert len(df) == 2
    assert df.loc["2024-01-02", "N"] == 6600.5


def test_parse_pageviews():
    payload = {"items": [{"timestamp": "2024010100", "views": 10},
                         {"timestamp": "2024010200", "views": 12}]}
    s = parse_pageviews(payload)
    assert s.index[1].day == 2 and s.sum() == 22
