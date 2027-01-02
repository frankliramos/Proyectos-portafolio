"""Abre los paneles con componente propio y comprueba los datos que reciben, en ambos idiomas."""
import json
import re
import sys
import tomllib
import types
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def open_panel(monkeypatch):
    """AppTest no monta componentes v2: se sustituye el montaje y se recogen sus datos."""
    st.cache_data.clear()
    st.cache_resource.clear()

    def run(script, lang=None, state=None):
        received = []
        monkeypatch.setattr(st.components.v2, "component", lambda name, css, js: lambda **kw: received.append(kw))
        app = AppTest.from_file(str(ROOT / script), default_timeout=120)
        if lang:
            app.query_params["lang"] = lang
        if state:
            app.session_state["panel"] = state
        app.run()
        assert not app.exception and not app.error
        return json.loads(json.dumps(received[-1]["data"], allow_nan=False))
    return run


@pytest.fixture
def small_model(monkeypatch):
    """La integración continua no instala PyTorch: el modelo devuelve aquí la referencia de cada motor."""
    class RULInference:
        def __init__(self, root):
            pass

        def predict_batch(self, ids, data):
            last = data.groupby("id")["RUL"].last()
            return {i: None if i == 2 else float(last[i]) for i in ids}
    module = types.ModuleType("src.inference")
    module.RULInference = RULInference
    monkeypatch.setitem(sys.modules, "src.inference", module)


@pytest.mark.parametrize("script", ["turbofan-predictive-maintenance/app.py",
                                    "turbofan-predictive-maintenance/dashboard/app.py"])
@pytest.mark.parametrize("lang, brand", [(None, "Portafolio de datos"), ("en", "Data portfolio")])
def test_turbofan_opens(open_panel, small_model, script, lang, brand):
    data = open_panel(script, lang)
    panel = data["panel"]
    assert data["lang"] == (lang or "es") and brand in data["brand"]
    assert len(panel["fleet"]) == 100 and panel["thresholds"] == {"critical": 30, "warning": 70}
    assert next(f for f in panel["fleet"] if f["id"] == 2)["rul"] is None
    first = min((f for f in panel["fleet"] if f["rul"] is not None), key=lambda f: f["rul"])
    assert panel["series"]["id"] == first["id"]


def test_turbofan_sends_every_sensor_of_the_chosen_engine(open_panel, small_model):
    series = open_panel("turbofan-predictive-maintenance/app.py", state={"engine": 68})["panel"]["series"]
    assert series["id"] == 68 and series["cycle"] == list(range(1, 188))
    assert {f"sensor_{n}" for n in range(1, 22)} <= set(series["columns"])
    assert series["columns"]["sensor_4"][-1] == 1427.25


def test_turbofan_published_figures(open_panel):
    pytest.importorskip("torch")
    fleet = open_panel("turbofan-predictive-maintenance/app.py")["panel"]["fleet"]
    estimates = {f["id"]: f["rul"] for f in fleet}
    assert sum(v < 30 for v in estimates.values()) == 21
    assert sum(30 <= v < 70 for v in estimates.values()) == 16
    assert min(estimates, key=estimates.get) == 34 and round(estimates[34], 1) == 4.2


@pytest.mark.parametrize("folder", [p.parent for p in ROOT.glob("*/panel/texts.toml")], ids=lambda p: p.parent.name)
def test_texts_exist_in_both_languages(folder):
    texts = tomllib.loads((folder / "texts.toml").read_text(encoding="utf-8"))
    for key, pair in texts.items():
        assert set(pair) == {"es", "en"} and all(pair.values()), key
        assert set(re.findall(r"{(\w+)}", pair["es"])) == set(re.findall(r"{(\w+)}", pair["en"])), key
    used = re.findall(r'\bt\("(\w+)"[,)]', (folder / "panel.js").read_text(encoding="utf-8"))
    assert set(used) <= set(texts), set(used) - set(texts)


def test_the_published_copy_is_identical():
    folder = ROOT / "turbofan-predictive-maintenance"
    assert (folder / "app.py").read_text() == (folder / "dashboard" / "app.py").read_text()
