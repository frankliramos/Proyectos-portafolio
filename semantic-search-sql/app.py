"""Panel de la evaluación: compara tres formas de buscar y recalcula la fusión de rankings."""
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

CARPETA = Path(__file__).parent / "evaluacion"
COLORES = {"palabras": "#3987e5", "significado": "#d95926", "combinada": "#00a888"}

st.set_page_config(page_title="Semantic Search SQL", page_icon="🔎", layout="wide")
ingles = st.sidebar.radio("Idioma / Language", ["Español", "English"],
                          index=int(st.query_params.get("lang") == "en")) == "English"


def t(espanol, texto):
    return texto if ingles else espanol


NOMBRES = {"palabras": t("Solo palabras", "Words only"), "significado": t("Solo significado", "Meaning only"),
           "combinada": t("Combinada", "Combined")}


@st.cache_data
def leer():
    return [json.loads((CARPETA / f"{n}.json").read_text(encoding="utf-8")) for n in ("posiciones", "relevantes")]


def combinar(listas, k, peso):
    """La misma fórmula que sql/buscar.sql, que usa k = 60 y el mismo peso para ambas listas."""
    puntos = {}
    for metodo, parte in (("significado", peso), ("palabras", 1 - peso)):
        for puesto, ident in enumerate(listas[metodo], 1):
            puntos[ident] = puntos.get(ident, 0) + parte / (k + puesto)
    return sorted((i for i in puntos if puntos[i] > 0), key=lambda i: (-puntos[i], i))


def grafico(x, series, titulo, alto, horizontal=False):
    figura = go.Figure()
    for metodo, valores in series.items():
        ejes = {"x": valores, "y": x, "orientation": "h"} if horizontal else {"x": x, "y": valores}
        figura.add_bar(**ejes, name=NOMBRES[metodo], marker_color=COLORES[metodo], marker_cornerradius=4,
                       hovertemplate=("%{y}: %{x:.2f}" if horizontal else "%{x}: %{y:.2f}")
                       + f"<extra>{NOMBRES[metodo]}</extra>")
    figura.update_layout(title=titulo, height=alto, barmode="group", bargap=0.3, bargroupgap=0.12,
                         paper_bgcolor="rgba(0,0,0,0)",
                         plot_bgcolor="rgba(0,0,0,0)", font_color="#e5e7eb",
                         margin={"t": 60, "b": 10, "l": 10, "r": 10},
                         legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 1, "xanchor": "right"})
    (figura.update_xaxes if horizontal else figura.update_yaxes)(gridcolor="#1f2937", range=[0, 1.05], title="P@5")
    if horizontal:
        figura.update_yaxes(autorange="reversed")
    return figura


posiciones, relevantes = leer()
st.title(t("Búsqueda semántica con SQL y pgvector", "Semantic search with SQL and pgvector"))
st.caption(t("Evaluación con 20 consultas sobre 5.000 reseñas en español. P@5 es la parte de los 5 primeros "
             "resultados que responde a la consulta.",
             "Evaluation with 20 queries on 5,000 Spanish-language reviews. P@5 is the share of the first 5 results "
             "that answers the query."))

st.sidebar.subheader(t("Fusión de rankings", "Rank fusion"))
k = st.sidebar.slider("k", 1, 200, 60, help=t("El proyecto usa 60. Un valor bajo premia los primeros puestos.",
                                              "The project uses 60. A low value favors the top positions."))
peso = st.sidebar.slider(t("Peso del significado", "Weight of meaning"), 0.0, 1.0, 0.5, 0.05,
                         help=t("El proyecto usa 0,5: ambas listas pesan lo mismo.",
                                "The project uses 0.5: both lists weigh the same."))

filas = []
for consulta, listas in posiciones.items():
    primeros = {"palabras": listas["palabras"][:5], "significado": listas["significado"][:5],
                "combinada": combinar(listas, k, peso)[:5]}
    filas.append({"consulta": consulta, **{m: len(set(ids) & set(relevantes[consulta])) / 5
                                           for m, ids in primeros.items()}})
tabla = pd.DataFrame(filas).set_index("consulta")

for columna, metodo in zip(st.columns(3), COLORES):
    vacias = sum(not posiciones[c][metodo] for c in posiciones) if metodo != "combinada" else 0
    columna.metric(f"P@5 · {NOMBRES[metodo]}", f"{tabla[metodo].mean():.2f}")
    columna.caption(t(f"{vacias} de 20 consultas sin resultados", f"{vacias} of 20 queries without results"))
if (k, peso) != (60, 0.5):
    st.info(t("Estás viendo una configuración distinta de la del proyecto. Algunos resultados nuevos no tienen "
              "revisión y cuentan como fallos.",
              "This configuration differs from the project's. Some of the new results were never reviewed and "
              "count as misses."))

st.plotly_chart(grafico(list(tabla.index), {m: tabla[m] for m in COLORES},
                        t("Precisión por consulta", "Precision by query"), 900, horizontal=True), width="stretch")

st.subheader(t("Explorar una consulta", "Explore a query"))
elegida = st.selectbox(t("Consulta", "Query"), list(posiciones))
listas = posiciones[elegida]
orden = combinar(listas, k, peso)[:5]
st.dataframe(pd.DataFrame([{
    t("Puesto", "Position"): n,
    t("Reseña", "Review"): ident,
    t("Puesto por significado", "Position by meaning"): str(listas["significado"].index(ident) + 1)
    if ident in listas["significado"] else "—",
    t("Puesto por palabras", "Position by words"): str(listas["palabras"].index(ident) + 1)
    if ident in listas["palabras"] else "—",
    t("Responde a la consulta", "Answers the query"): t("Sí", "Yes") if ident in relevantes[elegida] else "No",
} for n, ident in enumerate(orden, 1)]), hide_index=True, width="stretch")
st.caption(t("Se muestran identificadores porque los textos no se pueden redistribuir. Para buscar con tus propias "
             "frases, ejecuta el proyecto en local.",
             "Identifiers are shown because the texts cannot be redistributed. To search with your own phrases, "
             "run the project locally."))

with st.expander(t("Consulta SQL", "SQL query")):
    st.code((CARPETA.parent / "sql/buscar.sql").read_text(encoding="utf-8"), language="sql")
with st.expander(t("Tabla de precisión", "Precision table")):
    st.dataframe(tabla.rename(columns=NOMBRES).rename_axis(t("consulta", "query")), width="stretch")
