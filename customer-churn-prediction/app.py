"""Riesgo de abandono en telecomunicaciones y simulador individual."""
import json
import sys
from math import isfinite
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

PROJECT = next(p for p in Path(__file__).resolve().parents if (p / "panel").is_dir())
SHARED = next(p for p in PROJECT.parents if (p / "portfolio_ui").is_dir())
for folder in (SHARED, PROJECT):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import portfolio_ui as ui  # noqa: E402

from src.data_loader import load_raw_data  # noqa: E402
from src.preprocessing import get_train_test_splits, load_preprocessor, preprocess_data  # noqa: E402
from xgboost import XGBClassifier  # noqa: E402

lang = ui.start("churn", "Abandono de clientes", "Customer churn", ":material/group:")


@st.cache_resource(show_spinner=False)
def load_data_and_model(metadata_json):
    metadata = json.loads(metadata_json)
    path = PROJECT / "models" / metadata["model_file"]
    model = XGBClassifier()
    model.load_model(path)
    encoder = load_preprocessor(path)
    df = preprocess_data(load_raw_data(), encode=False)
    _, features, _, labels = get_train_test_splits(
        df, target=metadata["target"], test_size=metadata["test_size"], random_state=metadata["random_state"]
    )
    probs = model.predict_proba(encoder.transform(features))[:, 1]
    segments = []
    for mask in (probs <= 0.3, (probs > 0.3) & (probs <= 0.7), probs > 0.7):
        group = labels[mask]
        segments.append({"customers": len(group), "churned": int(group.sum())})
    data = {
        "segments": segments,
        "histogram": np.histogram(probs, bins=50, range=(0, 1))[0].tolist(),
        "threshold": metadata["decision_threshold"],
        "columns": metadata["input_columns"],
        "categories": metadata["category_mapping"],
    }
    return model, encoder, metadata, data


def predict(request, data, model, encoder):
    values = request["values"]
    for name in data["columns"]:
        value = values[name]
        if name in data["categories"]:
            if value not in data["categories"][name]:
                raise ValueError
            for service, missing in (("Internet Service", "No internet service"),
                                     ("Phone Service", "No phone service")):
                if missing in data["categories"][name] and (value == missing) != (values[service] == "No"):
                    raise ValueError
        elif type(value) not in (int, float) or not isfinite(value) or value < 0:
            raise ValueError
    if not float(values["Tenure Months"]).is_integer():
        raise ValueError
    sample = pd.DataFrame([values], columns=data["columns"])
    return float(model.predict_proba(encoder.transform(sample))[0, 1])


def panel_data():
    try:
        metadata_json = (PROJECT / "models" / "metadata.json").read_text(encoding="utf-8")
        model, encoder, metadata, summary = load_data_and_model(metadata_json)
    except FileNotFoundError:
        return {"error": "missingModel"}

    panel = summary.copy()
    metrics = PROJECT / "results" / "metrics.json"
    if not metrics.is_file():
        panel["warning"] = "missingMetrics"
    else:
        results = json.loads(metrics.read_text(encoding="utf-8"))
        if results["model_file"] != metadata["model_file"]:
            panel["warning"] = "wrongModel"
        else:
            panel["test"] = results["test"]
            panel["gain"] = results["feature_importance"]["gain"][:10]
            panel["scenario"] = results["business_scenario"]
    request = ui.value("customer")
    if isinstance(request, dict):
        try:
            probability = predict(request, panel, model, encoder)
        except (KeyError, TypeError, ValueError, OverflowError):
            probability = None
        panel["prediction"] = {"id": request.get("id"), "probability": probability}
    return panel


ui.show("churn", lang, PROJECT / "panel", panel_data(),
        source="customer-churn-prediction", on={"customer": lambda: None})
