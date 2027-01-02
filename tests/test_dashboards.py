"""Abre los paneles sin navegador, en ambos idiomas, y comprueba sus cifras principales."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]


def open_app(project, language="Español"):
    app = AppTest.from_file(str(ROOT / project / "app.py"), default_timeout=60).run()
    if language == "English":
        next(r for r in app.radio if r.label == "Idioma / Language").set_value("English").run()
    assert not app.exception
    return app


@pytest.mark.parametrize("language", ["Español", "English"])
@pytest.mark.parametrize("project, expected", [
    ("aws-sales-analytics", ["150,000", "7 / 10"]),
    ("semantic-search-sql", ["0.37", "0.73", "0.79"]),
    ("olist-complaints-search", ["68.3 %", "13.8 %", "40,950"]),
])
def test_dashboard_shows_the_published_figures(project, expected, language):
    values = [metric.value for metric in open_app(project, language).metric]
    assert set(expected) <= set(values), values


def test_empty_filters_do_not_break_the_dashboards():
    sales = open_app("aws-sales-analytics")
    sales.sidebar.multiselect[0].set_value([]).run()
    complaints = open_app("olist-complaints-search")
    complaints.multiselect[0].set_value([]).run()
    for app in (sales, complaints):
        assert not app.exception and app.info
