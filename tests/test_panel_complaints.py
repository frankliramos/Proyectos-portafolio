import pytest


@pytest.mark.parametrize("lang", ["es", "en"])
def test_complaints_figures(open_panel, lang):
    data = open_panel("olist-complaints-search/app.py", lang)
    assert data["lang"] == lang
    panel = data["panel"]
    assert panel["total"] == 40950
    assert round(100 * panel["overall"], 1) == 13.8
    topics = {r["theme"]: r for r in panel["topics"]}
    assert round(100 * topics["Mala atención"]["problem"], 1) == 68.3
    assert len(panel["reviews"]) == sum(r["reviews"] for r in topics.values()) == 1800
    assert any(r["delay_days"] is None for r in panel["reviews"])
    assert {m["language"] for m in panel["aws"]["models"]} == {"es", "pt"}
