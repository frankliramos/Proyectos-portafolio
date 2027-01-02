"""Panel de reclamos: cruza el tema de cada reseña con la entrega de su pedido."""
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DATA = Path(__file__).parent / "dashboard"
BLUE, ORANGE = "#3987e5", "#d95926"
DELIVERY = {"a tiempo": "On time", "tarde": "Late", "sin entrega": "Undelivered"}
THEMES = {"No llegó": "Not received", "Llegó roto": "Arrived broken", "Producto equivocado": "Wrong product",
          "Falta una parte": "Missing part", "Mala atención": "Poor service", "Satisfecho": "Satisfied"}

st.set_page_config(page_title="Customer Complaints", page_icon="📦", layout="wide")
english = st.sidebar.radio("Idioma / Language", ["Español", "English"],
                           index=int(st.query_params.get("lang") == "en")) == "English"


def t(spanish, text):
    return text if english else spanish


def theme_name(theme):
    return THEMES[theme] if english else theme


def delivery_name(delivery):
    return DELIVERY[delivery] if english else delivery.capitalize()


@st.cache_data
def load():
    return (pd.read_csv(DATA / "theme_reviews.csv"), pd.read_csv(DATA / "all_reviews.csv"),
            json.loads((DATA / "measurements.json").read_text(encoding="utf-8")))


def style(figure, title, height=380):
    figure.update_layout(title=title, height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                         font_color="#e5e7eb", margin={"t": 60, "b": 10, "l": 10, "r": 20}, bargap=0.35,
                         legend={"orientation": "h", "y": -0.2})
    figure.update_xaxes(gridcolor="#1f2937")
    figure.update_yaxes(gridcolor="#1f2937")
    return figure


reviews, totals, measurements = load()
overall = 100 * totals.loc[totals["delivery"] != "a tiempo", "reviews"].sum() / totals["reviews"].sum()

st.title(t("¿Por qué reclaman los clientes?", "Why do customers complain?"))
st.caption(t("40.950 reseñas de Olist cruzadas con la entrega de cada pedido. Para cada tema se usan las 300 reseñas "
             "más cercanas por significado.",
             "40,950 Olist reviews joined with the delivery of each order. Each topic uses the 300 reviews closest "
             "in meaning."))
complaints_tab, search_tab, aws_tab = st.tabs(t(["Hallazgos", "Explorar reseñas", "Comparación en AWS"],
                                                ["Findings", "Explore reviews", "AWS comparison"]))

with complaints_tab:
    summary = reviews.assign(problem=reviews["delivery"] != "a tiempo").groupby("theme").agg(
        problem=("problem", "mean"), score=("score", "mean")).sort_values("problem")
    summary["problem"] *= 100
    columns = st.columns(3)
    columns[0].metric(t("Mala atención: tarde o sin entrega", "Poor service: late or undelivered"),
                      f"{summary.loc['Mala atención', 'problem']:.1f} %")
    columns[1].metric(t("Todas las reseñas: tarde o sin entrega", "All reviews: late or undelivered"),
                      f"{overall:.1f} %")
    columns[2].metric(t("Reseñas analizadas", "Reviews analyzed"), f"{totals['reviews'].sum():,}")

    figure = go.Figure(go.Bar(
        x=summary["problem"], y=[theme_name(theme) for theme in summary.index], orientation="h", marker_color=BLUE,
        marker_cornerradius=4, text=summary["problem"].map("{:.1f} %".format), textposition="outside",
        cliponaxis=False, customdata=summary["score"],
        hovertemplate=t("%{y}: %{x:.1f} %<br>Nota media: %{customdata:.2f}<extra></extra>",
                        "%{y}: %{x:.1f} %<br>Average score: %{customdata:.2f}<extra></extra>")))
    figure.add_vline(x=overall, line_dash="dash", line_color="#9ca3af", annotation_position="top",
                     annotation_text=t(f"todas: {overall:.1f} %", f"all: {overall:.1f} %"))
    style(figure, t("Pedidos tarde o sin entrega, por tema", "Late or undelivered orders, by topic"))
    figure.update_xaxes(range=[0, 80], title="%")
    figure.update_yaxes(showgrid=False)
    st.plotly_chart(figure, width="stretch")
    st.markdown(t("Quienes se quejan de **mala atención** suelen tener un **problema de entrega**. En cambio, los "
                  "productos rotos no llegan más tarde que el resto. Son asociaciones, no prueban la causa.",
                  "Customers who complain about **poor service** usually have a **delivery problem**. Broken products, "
                  "however, are not delivered later than the rest. These are associations and do not prove the cause."))

with search_tab:
    columns = st.columns(4)
    theme = columns[0].selectbox(t("Tema", "Topic"), list(THEMES), format_func=theme_name)
    deliveries = columns[1].multiselect(t("Entrega", "Delivery"), list(DELIVERY), list(DELIVERY),
                                        format_func=delivery_name)
    low, high = columns[2].slider(t("Nota", "Score"), 1, 5, (1, 5))
    chosen = reviews[reviews["theme"] == theme]
    category = columns[3].selectbox(t("Categoría", "Category"), [None, *sorted(chosen["category"].dropna().unique())],
                                    format_func=lambda name: name or t("Todas", "All"))
    chosen = chosen[chosen["delivery"].isin(deliveries) & chosen["score"].between(low, high)]
    if category:
        chosen = chosen[chosen["category"] == category]
    if chosen.empty:
        st.info(t("Ninguna reseña cumple estos filtros.", "No review matches these filters."))
    else:
        late = chosen.loc[chosen["delivery"] == "tarde", "delay_days"]
        columns = st.columns(3)
        columns[0].metric(t("Reseñas", "Reviews"), len(chosen))
        columns[1].metric(t("Nota media", "Average score"), f"{chosen['score'].mean():.2f}")
        columns[2].metric(t("Mediana de días de atraso", "Median days late"),
                          "—" if late.empty else f"{late.median():.0f}")
        if not late.empty:
            figure = go.Figure(go.Histogram(
                x=late, xbins={"start": 0, "size": 5}, marker_color=ORANGE, marker_cornerradius=4,
                hovertemplate=t("%{x} días: %{y} reseñas<extra></extra>", "%{x} days: %{y} reviews<extra></extra>")))
            style(figure, t("Días de atraso de los pedidos tardíos", "Days late among late orders"), 300)
            figure.update_layout(bargap=0.05)
            figure.update_xaxes(title=t("días", "days"))
            figure.update_yaxes(title=t("reseñas", "reviews"))
            st.plotly_chart(figure, width="stretch")
        table = chosen[["position", "score", "delivery", "delay_days", "category", "state", "body"]].copy()
        table["delivery"] = table["delivery"].map(delivery_name)
        table.columns = t(["Cercanía", "Nota", "Entrega", "Días de atraso", "Categoría", "Estado", "Reseña (original)"],
                          ["Closeness", "Score", "Delivery", "Days late", "Category", "State", "Review (original)"])
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption(t("Un número negativo de días significa que llegó antes de lo prometido. Se ocultaron los textos "
                     "con correos o números de contacto.",
                     "A negative number of days means it arrived before the promised date. Texts with emails or "
                     "contact numbers were hidden."))

with aws_tab:
    st.markdown(t("Ambas bases recibieron los mismos 40.950 vectores. Las cifras son de la ejecución del 1 de enero de "
                  "2027; este panel no se conecta a AWS.",
                  "Both databases received the same 40,950 vectors. The figures come from the run on 1 January 2027; "
                  "this dashboard does not connect to AWS."))
    engines = pd.DataFrame(measurements["engines"])
    left, right = st.columns(2)
    figure = go.Figure(go.Bar(x=engines["engine"], y=engines["ms"], marker_color=BLUE, marker_cornerradius=4, width=0.4,
                              text=engines["ms"].map("{} ms".format), textposition="outside", cliponaxis=False,
                              hovertemplate="%{x}: %{y} ms<extra></extra>"))
    figure.add_hline(y=measurements["network_ms"], line_dash="dash", line_color="#9ca3af",
                     annotation_text=t("solo la red", "network only") + f": {measurements['network_ms']} ms",
                     annotation_position="top")
    style(figure, t("Mediana por búsqueda desde mi equipo", "Median per search from my computer"))
    figure.update_yaxes(title="ms", rangemode="tozero")
    left.plotly_chart(figure, width="stretch")

    models = pd.DataFrame(measurements["models"])
    language = right.radio(t("Idioma de la consulta", "Query language"), ["es", "pt"], horizontal=True,
                           format_func={"es": t("Español", "Spanish"), "pt": t("Portugués", "Portuguese")}.get)
    models = models[models["language"] == language]
    figure = go.Figure()
    for column, name, color in (("jina", "jina (local)", BLUE), ("titan", "Titan V2 (AWS)", ORANGE)):
        figure.add_bar(x=models["theme"].map(theme_name), y=models[column], name=name, marker_color=color,
                       marker_cornerradius=4, text=models[column].map("{:.2f}".format), textposition="outside",
                       cliponaxis=False, hovertemplate="%{x}: %{y:.2f}<extra>" + name + "</extra>")
    style(figure, t("Resultados con palabras del tema (P@50)", "Results with topic words (P@50)"), 330)
    figure.update_layout(bargroupgap=0.08)
    figure.update_yaxes(range=[0, 1.1])
    right.plotly_chart(figure, width="stretch")

    engines.columns = t(["Base", "Recall@50", "Recall@50 con filtros", "Mediana (ms)", "Mediana con filtros (ms)"],
                        ["Database", "Recall@50", "Recall@50 with filters", "Median (ms)", "Median with filters (ms)"])
    st.dataframe(engines, hide_index=True, width="stretch")

st.divider()
st.caption(t("Datos: ", "Data: ") + "[Brazilian E-Commerce Public Dataset by Olist]"
           "(https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), "
           "[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/).")
