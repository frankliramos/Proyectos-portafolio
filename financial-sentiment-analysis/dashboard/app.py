"""Análisis de titulares financieros en inglés con listas de palabras."""
import sys
from pathlib import Path

PROJECT = next(p for p in Path(__file__).resolve().parents if (p / "panel").is_dir())
if str(PROJECT.parent) not in sys.path:
    sys.path.insert(0, str(PROJECT.parent))

import portfolio_ui as ui  # noqa: E402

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

ui.show("sentiment", lang, PROJECT / "panel", source=PROJECT.name, data={
    "positive_words": sorted(POSITIVE_WORDS),
    "negative_words": sorted(NEGATIVE_WORDS),
    "headlines": SAMPLE_HEADLINES,
})
