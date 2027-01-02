"""Pronóstico de ventas y abandono de clientes en la base común."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SALES = "sales-forecasting"
CHURN = "customer-churn-prediction"


@pytest.mark.parametrize("project", [SALES, CHURN])
def test_dashboard_copy(project):
    for path in ["app.py", ".streamlit/config.toml"]:
        assert (ROOT / project / path).read_bytes() == (ROOT / project / "dashboard" / path).read_bytes()


@pytest.mark.parametrize("script, lang", [("app.py", "es"), ("dashboard/app.py", "en")])
def test_forecast_without_csv(open_panel, monkeypatch, script, lang):
    is_file = Path.is_file
    monkeypatch.setattr(Path, "is_file", lambda p: p.name != "data_forecast.csv" and is_file(p))
    data = open_panel(f"{SALES}/{script}", lang)
    assert data["lang"] == lang
    assert data["panel"] == {"rmsle": 0.40, "wape": 16.9}


def test_forecast_validation(open_panel):
    if not (ROOT / SALES / "dashboard/data_forecast.csv").exists():
        pytest.skip("El CSV de validación solo está disponible en local")
    data = open_panel(f"{SALES}/app.py")["panel"]
    assert len(data["dates"]) == 15
    assert sum(len(g["days"]) for g in data["groups"]) == 26730
    assert round(data["rmsle"], 2) == 0.40 and round(data["wape"], 1) == 16.9


@pytest.fixture
def churn_modules(monkeypatch):
    pytest.importorskip("sklearn")
    pytest.importorskip("xgboost")
    pytest.importorskip("openpyxl")
    # Los proyectos usan el mismo nombre de paquete, src.
    for name in list(sys.modules):
        if name == "src" or name.startswith("src."):
            monkeypatch.delitem(sys.modules, name)
    yield
    for name in list(sys.modules):
        if name == "src" or name.startswith("src."):
            sys.modules.pop(name)


@pytest.mark.parametrize("script, lang", [("app.py", "es"), ("dashboard/app.py", "en")])
def test_churn_metrics(open_panel, churn_modules, script, lang):
    data = open_panel(f"{CHURN}/{script}", lang)
    assert data["lang"] == lang
    panel = data["panel"]
    assert [s["customers"] for s in panel["segments"]] == [882, 402, 125]
    assert [s["churned"] for s in panel["segments"]] == [91, 185, 98]
    assert sum(panel["histogram"]) == 1409
    metrics = panel["test"]
    assert round(metrics["roc_auc"], 4) == 0.8566
    assert round(metrics["classification_report"]["Churn"]["recall"] * 100) == 22
    assert round(metrics["churn_rate"] * 100, 1) == 26.5
    assert metrics["confusion_matrix"] == [[1017, 18], [293, 81]]


def test_churn_simulator(open_panel, churn_modules):
    script = f"{CHURN}/app.py"
    panel = open_panel(script)["panel"]
    values = {name: panel["categories"].get(name, [0])[0] for name in panel["columns"]}
    values.update({"Internet Service": "No", "Multiple Lines": "No phone service"})
    for name, options in panel["categories"].items():
        if "No internet service" in options:
            values[name] = "No internet service"
    state = {"customer": {"id": 1, "values": values}}
    prediction = open_panel(script, state=state)["panel"]["prediction"]
    assert prediction["id"] == 1 and round(prediction["probability"], 3) == 0.287
    values["Tenure Months"] = -1
    assert open_panel(script, state=state)["panel"]["prediction"]["probability"] is None
