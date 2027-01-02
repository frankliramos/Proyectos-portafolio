"""Panel de sentimiento: FinBERT junto a las listas de palabras, y las listas solas si el modelo no carga."""
from pathlib import Path

import pytest

PROJECT = Path(__file__).resolve().parents[1] / "financial-sentiment-analysis"
SCRIPTS = ["financial-sentiment-analysis/app.py", "financial-sentiment-analysis/dashboard/app.py"]


@pytest.fixture
def finbert(monkeypatch):
    monkeypatch.syspath_prepend(str(PROJECT))
    import finbert
    return finbert


@pytest.mark.parametrize("lang", ["es", "en"])
@pytest.mark.parametrize("script", SCRIPTS)
def test_panel_opens_before_loading_the_model(open_panel, finbert, monkeypatch, script, lang):
    monkeypatch.setattr(finbert, "load", lambda: pytest.fail("El modelo solo se carga cuando el panel lo pide"))
    data = open_panel(script, lang)
    assert data["lang"] == lang
    panel = data["panel"]
    assert panel["status"] == "loading" and panel["scores"] == []
    assert len(panel["headlines"]) == 10
    assert {"beat", "revenue"} <= set(panel["positive_words"])
    assert {"loss", "fall"} <= set(panel["negative_words"])
    assert set(panel["positive_words"]).isdisjoint(panel["negative_words"])


def test_requested_texts_are_scored_and_limited(open_panel, finbert, monkeypatch):
    monkeypatch.setattr(finbert, "load", lambda: lambda texts: [[0.7, 0.2, 0.1] for _ in texts])
    request = ["Profit rises", " ", 5, "x" * 3000] + ["Loss"] * 200
    panel = open_panel(SCRIPTS[0], state={"texts": request})["panel"]
    assert panel["status"] == "ready"
    assert panel["scores"][0] == ["Profit rises", [0.7, 0.2, 0.1]]
    assert len(panel["scores"][1][0]) == 2000 and len(panel["scores"]) == 98


def test_word_lists_remain_when_the_model_fails(open_panel, finbert, monkeypatch):
    def fail():
        raise OSError("sin conexión")
    monkeypatch.setattr(finbert, "load", fail)
    panel = open_panel(SCRIPTS[0], state={"texts": ["Profit rises"]})["panel"]
    assert panel["status"] == "failed" and panel["scores"] == [] and panel["positive_words"]


def test_finbert_on_the_sample_headlines(finbert, open_panel):
    """Con el modelo en la caché local: mismas probabilidades que la implementación de referencia."""
    pytest.importorskip("torch")
    hub = pytest.importorskip("huggingface_hub")
    pytest.importorskip("tokenizers")
    if not hub.try_to_load_from_cache(finbert.MODEL, "pytorch_model.bin", revision=finbert.REVISION):
        pytest.skip("El modelo no está descargado")
    headlines = open_panel(SCRIPTS[0])["panel"]["headlines"]
    scores = finbert.load()([text for text, _ in headlines])
    assert all(sum(odds) == pytest.approx(1, abs=1e-5) for odds in scores)
    # Valores de BertForSequenceClassification (transformers 5.0) con la misma revisión.
    assert scores[0] == pytest.approx([0.945, 0.031, 0.023], abs=1e-3)
    assert scores[5] == pytest.approx([0.240, 0.353, 0.408], abs=1e-3)
    assert [finbert.LABELS[odds.index(max(odds))] for odds in scores] == [label for _, label in headlines]


def test_sentiment_copies_match():
    for file in ("app.py", ".streamlit/config.toml"):
        assert (PROJECT / file).read_bytes() == (PROJECT / "dashboard" / file).read_bytes()
