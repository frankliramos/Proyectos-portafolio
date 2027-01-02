"""Titulares financieros en inglés: FinBERT frente a contar palabras."""
import logging
import sys
from pathlib import Path

import streamlit as st

PROJECT = next(p for p in Path(__file__).resolve().parents if (p / "panel").is_dir())
for folder in (PROJECT.parent, PROJECT):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import finbert  # noqa: E402
import portfolio_ui as ui  # noqa: E402

MAX_TEXTS, MAX_CHARACTERS = 100, 2000

lang = ui.start("sentiment", "Sentimiento financiero", "Financial sentiment", ":material/article:")

# Word lists used by the demo.
POSITIVE_WORDS = {
    "increase", "growth", "profit", "revenue", "gain", "rise", "surpass",
    "beat", "record", "strong", "improve", "expand", "outperform", "exceed",
    "robust", "positive", "successful", "win", "advance", "upgrade",
}
NEGATIVE_WORDS = {
    "decrease", "loss", "decline", "fall", "drop", "miss", "weak", "poor",
    "negative", "reduce", "cut", "lay", "layoff", "default", "bankruptcy",
    "downgrade", "risk", "fail", "crash", "debt",
}


# Sample headlines, made up for the demo.
SAMPLE_HEADLINES = [
    ("Apple reports record quarterly revenue, beating analyst expectations.", "positive"),
    ("Company announces significant layoffs amid declining sales.", "negative"),
    ("Federal Reserve keeps interest rates unchanged at current levels.", "neutral"),
    ("Startup secures $50M Series B to expand into European markets.", "positive"),
    ("Oil prices fall sharply due to oversupply concerns.", "negative"),
    ("Quarterly earnings meet consensus estimates; guidance unchanged.", "neutral"),
    ("Merger agreement expected to boost combined market share by 30%.", "positive"),
    ("Regulator launches investigation into alleged accounting fraud.", "negative"),
    ("Annual general meeting approves new board members by majority vote.", "neutral"),
    ("Tech firm beats revenue forecast and raises full-year outlook.", "positive"),
]


@st.cache_resource(show_spinner=False)
def load_model():
    return finbert.load()


def score(request):
    """Estado del modelo y probabilidades de cada texto pedido. El modelo se carga con la primera petición."""
    if not isinstance(request, list):
        return "loading", []
    texts = [text[:MAX_CHARACTERS] for text in request[:MAX_TEXTS] if isinstance(text, str) and text.strip()]
    try:
        return "ready", list(zip(texts, load_model()(texts)))
    except Exception:  # sin red, sin memoria o sin PyTorch: el panel sigue con las listas de palabras
        logging.getLogger(__name__).exception("No se pudo usar FinBERT")
        return "failed", []


status, scores = score(ui.value("texts"))
ui.show("sentiment", lang, PROJECT / "panel", source=PROJECT.name, data={
    "positive_words": sorted(POSITIVE_WORDS),
    "negative_words": sorted(NEGATIVE_WORDS),
    "headlines": SAMPLE_HEADLINES,
    "status": status,
    "scores": scores,
    "labels": finbert.LABELS,
    "limits": {"texts": MAX_TEXTS, "characters": MAX_CHARACTERS},
    "model_url": f"https://huggingface.co/{finbert.MODEL}/tree/{finbert.REVISION}",
}, on={"texts": lambda: None})
