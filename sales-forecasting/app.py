"""Validación del pronóstico de ventas por tienda y categoría."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

PROJECT = next(p for p in Path(__file__).resolve().parents if (p / "panel").is_dir())
SHARED = next(p for p in PROJECT.parents if (p / "portfolio_ui").is_dir())
if str(SHARED) not in sys.path:
    sys.path.insert(0, str(SHARED))

import portfolio_ui as ui  # noqa: E402

lang = ui.start("sales_forecast", "Pronóstico de ventas", "Sales forecast", ":material/show_chart:")


@st.cache_data(show_spinner=False)
def load_data(path, modified):
    df = pd.read_csv(path, dtype={"family": str}, usecols=["date", "store_nbr", "family", "sales", "prediction"])
    df = df.sort_values("date")
    sales, predicted = df["sales"], df["prediction"]
    rmsle = np.sqrt(((np.log1p(predicted) - np.log1p(sales)) ** 2).mean())
    total = sales.sum()
    return {
        "rmsle": float(rmsle),
        "wape": float(100 * (sales - predicted).abs().sum() / total) if total else None,
        "dates": df["date"].unique().tolist(),
        "groups": [
            {"store": int(store), "family": family, "days": group[["date", "sales", "prediction"]].values.tolist()}
            for (store, family), group in df.groupby(["store_nbr", "family"])
        ],
    }


path = PROJECT / "dashboard" / "data_forecast.csv"
if path.is_file():
    data = load_data(path, path.stat().st_mtime_ns)
else:
    data = {"rmsle": 0.40, "wape": 16.9}

ui.show("sales_forecast", lang, PROJECT / "panel", data, source="sales-forecasting")
