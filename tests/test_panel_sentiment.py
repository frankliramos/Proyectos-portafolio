from pathlib import Path

import pytest


@pytest.mark.parametrize("lang", ["es", "en"])
@pytest.mark.parametrize("script", ["app.py", "dashboard/app.py"])
def test_sentiment_examples(open_panel, script, lang):
    data = open_panel(f"financial-sentiment-analysis/{script}", lang)
    assert data["lang"] == lang
    panel = data["panel"]
    assert len(panel["headlines"]) == 10
    assert {"beat", "revenue"} <= set(panel["positive_words"])
    assert {"loss", "fall"} <= set(panel["negative_words"])
    assert set(panel["positive_words"]).isdisjoint(panel["negative_words"])


def test_sentiment_copies_match():
    folder = Path(__file__).resolve().parents[1] / "financial-sentiment-analysis"
    for file in ("app.py", ".streamlit/config.toml"):
        assert (folder / file).read_bytes() == (folder / "dashboard" / file).read_bytes()
