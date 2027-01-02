"""Fixture para abrir un panel con componente propio y leer sus datos."""
import json
import sys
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
