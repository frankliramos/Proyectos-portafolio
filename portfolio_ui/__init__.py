"""Base visual de los paneles: página, idioma, navegación y componente.

Un panel aporta tres archivos en su carpeta (panel.js, panel.css y texts.toml) y los datos desde Python.
"""
import tomllib
from pathlib import Path

import streamlit as st

HERE = Path(__file__).parent
REPOSITORY = "https://github.com/frankliramos/Proyectos-portafolio"
KEY = "panel"

# Color de cada cuarto: pared, luz de ventana, acento y posición de la luz.
ROOMS = {
    "complaints": "--w1:#400f24;--w2:#621933;--lt:#8c3548;--ac:#f0cc64;--sx:34vw;--sy:-6vh;--sr:-16deg;--sk:-22deg",
    "turbofan": "--w1:#082a32;--w2:#103e48;--lt:#23626b;--ac:#eeb06b;--sx:4vw;--sy:12vh;--sr:12deg;--sk:18deg",
    "sales_forecast": "--w1:#122768;--w2:#1d3b94;--lt:#385ab2;--ac:#efc173;--sx:44vw;--sy:2vh;--sr:-8deg;--sk:-30deg",
    "aws_sales": "--w1:#0c3120;--w2:#154a31;--lt:#2a6745;--ac:#f1d891;--sx:14vw;--sy:-10vh;--sr:20deg;--sk:10deg",
    "semantic_search": "--w1:#3b2706;--w2:#583c0e;--lt:#78561d;--ac:#a9d8f0;--sx:38vw;--sy:10vh;--sr:-24deg;--sk:-8deg",
    "churn": "--w1:#531c0e;--w2:#742c17;--lt:#924526;--ac:#f2d9bb;--sx:8vw;--sy:-4vh;--sr:8deg;--sk:28deg",
    "sentiment": "--w1:#1d232e;--w2:#2e3646;--lt:#4b566a;--ac:#ffffff;--sx:28vw;--sy:6vh;--sr:-12deg;--sk:-16deg",
}

# Cuarto, nombre en español, nombre en inglés, color de la marca y dirección publicada.
PANELS = [
    ("complaints", "Quejas", "Complaints", "#a83a54", "franklin-customer-complaints"),
    ("turbofan", "Motores", "Engines", "#217480", "proyectos-portafolio-fvuxxicflgewt7jxjtdzd"),
    ("sales_forecast", "Pronóstico", "Forecast", "#3f68d8", "proyectos-portafolio-amcgczthtr4a7s3epewp2q"),
    ("aws_sales", "Pedidos", "Orders", "#2b7a50", "franklin-aws-sales"),
    ("semantic_search", "Búsqueda", "Search", "#a87818", "franklin-semantic-search"),
    ("churn", "Abandono", "Churn", "#c95a2c", "proyectos-portafolio-batbljpwqey6pemu5s2dr7"),
    ("sentiment", "Sentimiento", "Sentiment", "#6b7a94", "proyectos-portafolio-erzcz3etb9efmhgmw8qxep"),
]

PAGE_CSS = """
.stApp { background: var(--w1); }
[data-testid="stHeader"] { display: none; }
[data-testid="stMainBlockContainer"] { max-width: none; padding: 0; }
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] { gap: 0; }
[data-testid="stElementContainer"]:has(style) { display: none; }
"""


def start(room, title_es, title_en, icon):
    """Configura la página y devuelve el idioma, "es" o "en". Debe ser la primera llamada a Streamlit."""
    lang = "en" if st.query_params.get("lang") == "en" else "es"
    st.set_page_config(page_title=title_en if lang == "en" else title_es, page_icon=icon, layout="wide")
    st.html(f"<style>:root {{ {ROOMS[room]} }}{PAGE_CSS}</style>")
    return lang


def value(name, default=None):
    """Último valor que el panel envió con ui.send(name, valor)."""
    state = st.session_state.get(KEY)
    current = state.get(name) if state else None
    return default if current is None else current


def show(room, lang, folder, data, source, on=None):
    """Dibuja el panel.

    folder: carpeta con panel.js, panel.css y texts.toml. data: diccionario que se puede pasar a JSON.
    source: ruta del proyecto en GitHub. on: {nombre: función} por cada aviso que envía el panel.
    """
    folder = Path(folder)
    texts = tomllib.loads((folder / "texts.toml").read_text(encoding="utf-8"))
    css, js = ((HERE / name).read_text(encoding="utf-8") + "\n" + (folder / other).read_text(encoding="utf-8")
               for name, other in (("base.css", "panel.css"), ("base.js", "panel.js")))
    mount = st.components.v2.component(f"portfolio_{room}", css=css, js=js)
    english = lang == "en"
    handlers = {"lang": lambda: st.query_params.update(lang=st.session_state[KEY]["lang"]), **(on or {})}
    return mount(key=KEY, data={
        "lang": lang,
        "room": room,
        "brand": "Franklin Ramos · " + ("Data portfolio" if english else "Portafolio de datos"),
        "nav": [{"room": r, "name": en if english else es, "color": color,
                 "url": f"https://{host}.streamlit.app/?lang={lang}"} for r, es, en, color, host in PANELS],
        "source": f"{REPOSITORY}/tree/main/{source}",
        "text": {key: pair[lang] for key, pair in texts.items()},
        "panel": data,
    }, **{f"on_{name}_change": handler for name, handler in handlers.items()})
