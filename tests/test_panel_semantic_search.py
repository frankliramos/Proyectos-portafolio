"""Abre el panel de búsqueda semántica y comprueba las métricas en ambos idiomas."""
import pytest


@pytest.mark.parametrize("lang, brand", [(None, "Portafolio de datos"), ("en", "Data portfolio")])
def test_semantic_search_opens_with_published_figures(open_panel, lang, brand):
    data = open_panel("semantic-search-sql/app.py", lang)
    panel = data["panel"]
    assert data["lang"] == (lang or "es") and brand in data["brand"]
    assert len(panel["queries"]) == 20
    scores = panel["p_at_5"]
    assert round(scores["words"], 2) == 0.37
    assert round(scores["meaning"], 2) == 0.73
    assert round(scores["combined"], 2) == 0.79
    assert "FULL JOIN palabras" in panel["sql"]
