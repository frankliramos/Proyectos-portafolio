"""Reseñas de Olist por tema, nota y entrega, con las mediciones de búsqueda en AWS."""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT = Path(__file__).resolve().parent
if str(PROJECT.parent) not in sys.path:
    sys.path.insert(0, str(PROJECT.parent))

import portfolio_ui as ui  # noqa: E402

lang = ui.start("complaints", "Quejas de clientes", "Customer complaints", ":material/inventory_2:")


@st.cache_data(show_spinner=False)
def load():
    folder = PROJECT / "dashboard"
    totals = pd.read_csv(folder / "all_reviews.csv")
    reviews = pd.read_csv(folder / "theme_reviews.csv")
    topics = reviews.assign(problem=reviews.delivery != "a tiempo").groupby("theme").agg(
        reviews=("score", "size"), problem=("problem", "mean"), score=("score", "mean"))
    total = int(totals.reviews.sum())
    return {
        "total": total,
        "overall": int(totals.loc[totals.delivery != "a tiempo", "reviews"].sum()) / total,
        "delivery_totals": totals.to_dict("records"),
        "topics": topics.sort_values("problem", ascending=False).reset_index().to_dict("records"),
        "reviews": reviews.astype(object).where(reviews.notna(), None).to_dict("records"),
        "aws": json.loads((folder / "measurements.json").read_text(encoding="utf-8")),
    }


ui.show("complaints", lang, PROJECT / "panel", source=PROJECT.name, data=load())
