"""Panel de la evaluación: compara tres formas de buscar y recalcula la fusión de rankings."""
import json
import sys
from pathlib import Path

import streamlit as st

PROJECT = next(p for p in Path(__file__).resolve().parents if (p / "panel").is_dir())
SHARED = next(p for p in PROJECT.parents if (p / "portfolio_ui").is_dir())
if str(SHARED) not in sys.path:
    sys.path.insert(0, str(SHARED))

import portfolio_ui as ui  # noqa: E402

EVAL_DIR = PROJECT / "evaluacion"

lang = ui.start("semantic_search", "Búsqueda semántica con SQL y pgvector", "Semantic search with SQL and pgvector",
                ":material/search:")


def combinar(listas, k=60, peso=0.5):
    """La misma fórmula que sql/buscar.sql, que usa k = 60 y el mismo peso para ambas listas."""
    puntos = {}
    for metodo, parte in (("significado", peso), ("palabras", 1 - peso)):
        for puesto, ident in enumerate(listas[metodo], 1):
            puntos[ident] = puntos.get(ident, 0) + parte / (k + puesto)
    return sorted((i for i in puntos if puntos[i] > 0), key=lambda i: (-puntos[i], i))


@st.cache_data(show_spinner=False)
def load():
    posiciones = json.loads((EVAL_DIR / "posiciones.json").read_text(encoding="utf-8"))
    relevantes = json.loads((EVAL_DIR / "relevantes.json").read_text(encoding="utf-8"))
    sql = (PROJECT / "sql/buscar.sql").read_text(encoding="utf-8")
    queries = list(posiciones)
    totals = {"words": 0.0, "meaning": 0.0, "combined": 0.0}
    for query in queries:
        listas = posiciones[query]
        rel = set(relevantes[query])
        totals["words"] += len(set(listas["palabras"][:5]) & rel) / 5
        totals["meaning"] += len(set(listas["significado"][:5]) & rel) / 5
        totals["combined"] += len(set(combinar(listas, 60, 0.5)[:5]) & rel) / 5
    count = len(queries) or 1
    p_at_5 = {key: value / count for key, value in totals.items()}
    return {
        "queries": queries,
        "posiciones": posiciones,
        "relevantes": relevantes,
        "p_at_5": p_at_5,
        "sql": sql,
    }


ui.show("semantic_search", lang, PROJECT / "panel", source="semantic-search-sql", data=load())
