"""Panel de mantenimiento predictivo con NASA CMAPSS FD001."""
import sys
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

PROJECT = next(p for p in Path(__file__).resolve().parents if (p / "src").is_dir() and (p / "models").is_dir())
SHARED = next(p for p in PROJECT.parents if (p / "portfolio_ui").is_dir())
for folder in (SHARED, PROJECT):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import portfolio_ui as ui  # noqa: E402
from src.inference import RULInference  # noqa: E402

CRITICAL, WARNING = 30, 70

lang = ui.start("turbofan", "Mantenimiento predictivo de motores", "Engine predictive maintenance",
                ":material/mode_fan:")


@st.cache_resource(show_spinner=False)
def load_model():
    return RULInference(PROJECT)


@st.cache_data(show_spinner=False)
def load_data():
    data = pd.read_parquet(PROJECT / "data" / "processed" / "fd001_test_prepared.parquet")
    data = data.rename(columns={"unit_id": "id", "time_cycles": "cycle"})
    return data.sort_values(["id", "cycle"]).reset_index(drop=True)


@st.cache_data(show_spinner="RUL…")
def estimate_fleet():
    """Estimación, referencia y último ciclo de cada motor; None si no hay predicción."""
    data = load_data()
    estimates = load_model().predict_batch(data["id"].unique().tolist(), data)
    last = data.groupby("id").last()
    return [{"id": int(i), "rul": None if value is None or np.isnan(value) else float(value),
             "real": float(last.at[i, "RUL"]) if "RUL" in last else None, "cycle": int(last.at[i, "cycle"])}
            for i, value in estimates.items()]


def series(engine):
    """Todas las medidas de un motor, por columnas."""
    data = load_data()
    data = data[data["id"] == engine]
    return {"id": engine, "cycle": data["cycle"].astype(int).tolist(),
            "columns": {c: data[c].tolist() for c in data.columns if c not in ("id", "cycle")}}


def recompute():
    """Con cifras idénticas el navegador no vería cambio alguno: el contador le avisa de que se ha terminado."""
    estimate_fleet.clear()
    st.session_state["runs"] = st.session_state.get("runs", 0) + 1


def stop(key, error):
    texts = tomllib.loads((PROJECT / "panel" / "texts.toml").read_text(encoding="utf-8"))
    st.error(texts[key][lang].format(error=error))
    st.stop()


try:
    load_data()
    metrics = pd.read_csv(PROJECT / "results" / "metrics_lstm_test.csv").iloc[0].to_dict()
except Exception as error:
    stop("error_data", error)
try:
    fleet = estimate_fleet()
except Exception as error:
    stop("error_model", error)

ids = {f["id"] for f in fleet}
urgent = min(fleet, key=lambda f: np.inf if f["rul"] is None else f["rul"])["id"]
chosen = ui.value("engine", urgent)

ui.show("turbofan", lang, PROJECT / "panel", source="turbofan-predictive-maintenance", data={
    "fleet": fleet,
    "metrics": metrics,
    "runs": st.session_state.get("runs", 0),
    "thresholds": {"critical": CRITICAL, "warning": WARNING},
    "series": series(chosen if chosen in ids else urgent),
    "card": f"{ui.REPOSITORY}/blob/main/turbofan-predictive-maintenance/"
            f"MODEL_CARD{'_ES' if lang == 'es' else ''}.md",
}, on={"engine": lambda: None, "recompute": recompute})
