"""Diseño común de los paneles del portafolio: cabecera, tarjetas y estilo de las gráficas."""
from html import escape

import streamlit as st

BLUE, ORANGE, GREY = "#2a78d6", "#eb6834", "#c5ccd8"
INK, MUTED, GRID = "#101828", "#5b6475", "#e8ebf0"
FONT = "Inter, system-ui, sans-serif"
REPOSITORY = "https://github.com/frankliramos/Proyectos-portafolio"

CSS = """
header[data-testid="stHeader"] { background: transparent; }
[data-testid="stMainBlockContainer"] { max-width: 1200px; padding: 2.2rem 1.5rem 3rem; }
.pf-brand { font: 600 0.95rem Inter, sans-serif; color: #101828; padding-top: 0.35rem; }
.pf-brand span { color: #5b6475; font: 400 0.9rem Inter, sans-serif; }
.pf-hero { background: radial-gradient(120% 140% at 100% 0%, #1c3358 0%, #0b1220 60%); color: #fff;
    border-radius: 20px; padding: 2.4rem 2.6rem; }
.pf-eyebrow { color: #ff9a6c; font-size: 0.75rem; font-weight: 600; letter-spacing: 0.14em; text-transform: uppercase; }
.pf-hero h1 { color: #fff; font-size: clamp(1.7rem, 4vw, 2.7rem); line-height: 1.15; max-width: 24ch;
    margin: 0.6rem 0 0.8rem; padding: 0; }
.pf-hero p { color: #b9c4d8; max-width: 70ch; margin: 0; }
.pf-tags { display: flex; flex-wrap: wrap; gap: 0.5rem; margin-top: 1.4rem; }
.pf-tags span { border: 1px solid #ffffff30; border-radius: 99px; padding: 0.2rem 0.75rem; font-size: 0.78rem;
    color: #dbe3f1; }
[data-testid="stMetric"] { background: #fff; border: 1px solid #e4e7ec; border-radius: 16px; padding: 1.1rem 1.3rem;
    box-shadow: 0 1px 2px #1018280d; height: 100%; }
[data-testid="stMetricLabel"] p { color: #5b6475; font-size: 0.85rem; white-space: normal; }
h1, h2, h3, [data-testid="stMetricValue"] { letter-spacing: -0.02em; }
[data-testid="stMetricValue"] { font-family: Sora, Inter, sans-serif; font-size: 2.3rem;
    font-weight: 700; color: #101828; }
div[class*="st-key-card"] { background: #fff; border-color: #e4e7ec; border-radius: 16px;
    box-shadow: 0 1px 2px #1018280d; }
div[class*="st-key-card"] h3 { font-size: 1.05rem; padding: 0 0 0.2rem; }
[data-baseweb="tab-list"] { gap: 0.4rem; }
[data-baseweb="tab"] { border-radius: 99px; padding: 0 1.1rem; height: 2.4rem; background: #fff;
    border: 1px solid #e4e7ec; }
[data-baseweb="tab"][aria-selected="true"] { background: #101828; border-color: #101828; }
[data-baseweb="tab"][aria-selected="true"] p { color: #fff; }
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none; }
.pf-point { border-left: 3px solid #c5ccd8; padding: 0.1rem 0 0.1rem 0.9rem; margin: 0.9rem 0; color: #5b6475;
    font-size: 0.92rem; }
.pf-point b { display: block; color: #101828; font: 700 1.25rem Sora, sans-serif; }
.pf-point.pf-strong { border-color: #eb6834; }
.pf-footer { border-top: 1px solid #e4e7ec; margin-top: 1.5rem; padding-top: 1rem; color: #5b6475;
    font-size: 0.82rem; }
@media (max-width: 640px) {
    [data-testid="stMainBlockContainer"] { padding: 3rem 0.9rem 2rem; }
    .pf-hero { padding: 1.5rem 1.3rem; border-radius: 16px; }
}
"""


def header():
    """Inyecta los estilos, pinta la marca y el selector de idioma. Devuelve True si está en inglés."""
    st.html(f"<style>{CSS}</style>")
    brand, language = st.columns([3, 2], vertical_alignment="center")
    with language.container(horizontal=True, horizontal_alignment="right"):
        english = st.radio("Idioma / Language", ["Español", "English"], index=int(st.query_params.get("lang") == "en"),
                           horizontal=True, label_visibility="collapsed", width="content") == "English"
    brand.html(f'<div class="pf-brand">Franklin Ramos <span>· {"Data portfolio" if english else "Portafolio de datos"}'
               "</span></div>")
    return english


def hero(eyebrow, headline, summary, tags):
    chips = "".join(f"<span>{escape(tag)}</span>" for tag in tags)
    st.html(f'<div class="pf-hero"><div class="pf-eyebrow">{escape(eyebrow)}</div><h1>{escape(headline)}</h1>'
            f'<p>{escape(summary)}</p><div class="pf-tags">{chips}</div></div>')


def card(name):
    """Tarjeta blanca; `name` debe ser único en la página."""
    return st.container(border=True, key=f"card-{name}", height="stretch")


def point(value, text, strong=False):
    st.html(f'<div class="pf-point{" pf-strong" if strong else ""}"><b>{escape(value)}</b>{escape(text)}</div>')


def chart(figure, height=380, container=st):
    figure.update_layout(height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                         font={"family": FONT, "color": MUTED, "size": 13}, margin={"t": 24, "b": 8, "l": 8, "r": 8},
                         hoverlabel={"bgcolor": INK, "font_color": "#fff", "font_family": FONT},
                         legend={"orientation": "h", "y": 1.02, "yanchor": "bottom", "x": 0})
    figure.update_xaxes(showgrid=False, zeroline=False, fixedrange=True, automargin=True)
    figure.update_yaxes(gridcolor=GRID, zeroline=False, fixedrange=True, automargin=True)
    container.plotly_chart(figure, width="stretch", theme=None, config={"displayModeBar": False})


def footer(text):
    """`text` admite markdown; siempre añade el enlace al código."""
    st.html('<div class="pf-footer"></div>')
    st.caption(f"{text} · [GitHub]({REPOSITORY})")
