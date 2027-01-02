"""Abre los paneles con componente propio y comprueba los datos que reciben, en ambos idiomas."""
import csv
import re
import statistics
import sys
import tomllib
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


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
    results = ROOT / "turbofan-predictive-maintenance/results/metrics_lstm_test.csv"
    with results.open() as file:
        row = next(csv.DictReader(file))
    assert panel["metrics"] == pytest.approx({key: float(value) for key, value in row.items()})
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
    panel = open_panel("turbofan-predictive-maintenance/app.py")["panel"]
    fleet = panel["fleet"]
    metrics = panel["metrics"]
    assert metrics["n_engines"] == len(fleet) == 100
    assert round(metrics["mae"], 2) == 13.87
    assert round(metrics["rmse"], 2) == 18.09
    assert round(metrics["r2"], 2) == 0.81
    errors = [f["rul"] - f["real"] for f in fleet]
    mse = statistics.mean(e ** 2 for e in errors)
    assert round(statistics.mean(map(abs, errors)), 2) == 13.87
    assert round(mse ** 0.5, 2) == 18.09
    assert round(1 - mse / statistics.pvariance(f["real"] for f in fleet), 2) == 0.81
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
