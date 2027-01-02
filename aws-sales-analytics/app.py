"""Panel de ventas por canal. Ejecuta la misma consulta SQL que se usó en Amazon Athena."""
import sqlite3
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).parent
COLORS = {"Online": "#3987e5", "Tienda": "#d95926", "Marketplace": "#00a888"}
GRID = "#1f2937"

st.set_page_config(page_title="AWS Sales Analytics", page_icon="🛒", layout="wide")
english = st.sidebar.radio("Idioma / Language", ["Español", "English"],
                           index=int(st.query_params.get("lang") == "en")) == "English"


def t(spanish, text):
    return text if english else spanish


def channel(name):
    return "Store" if english and name == "Tienda" else name


@st.cache_data
def load():
    orders = pd.read_csv(ROOT / "data/orders/orders.csv")
    channels = pd.read_csv(ROOT / "data/channels/channels.csv")
    with sqlite3.connect(":memory:") as connection:
        orders.to_sql("orders", connection, index=False)
        channels.to_sql("channels", connection, index=False)
        ranking = pd.read_sql_query((ROOT / "sql/02_monthly_sales.sql").read_text(encoding="utf-8"), connection)
    orders = orders.merge(channels, on="channel_id")
    orders["sales_month"] = orders["order_date"].str[:7]
    return orders, ranking


def bars(data, x, y, names, title):
    figure = go.Figure()
    for name in names:
        part = data[data["channel_name"] == name]
        figure.add_bar(x=part[x], y=part[y], name=channel(name), marker_color=COLORS[name], marker_cornerradius=4,
                       text=part[y].map("{:,.0f}".format), textposition="outside", cliponaxis=False,
                       hovertemplate="%{x} · %{y:,.0f} CLP<extra>" + channel(name) + "</extra>")
    figure.update_layout(title=title, barmode="group", bargap=0.35, bargroupgap=0.08, height=380,
                         paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font_color="#e5e7eb",
                         legend={"orientation": "h", "y": -0.15}, margin={"t": 60, "b": 10, "l": 10, "r": 10})
    figure.update_xaxes(type="category")
    figure.update_yaxes(gridcolor=GRID, title="CLP", rangemode="tozero")
    return figure


orders, ranking = load()
st.title(t("Ventas por canal con AWS y SQL", "Sales by channel with AWS and SQL"))
st.caption(t("10 pedidos sintéticos. La consulta se ejecutó en Amazon Athena; este panel la repite con SQLite.",
             "10 synthetic orders. The query ran on Amazon Athena; this dashboard repeats it with SQLite."))

all_months = sorted(orders["sales_month"].unique())
months = st.sidebar.multiselect(t("Mes", "Month"), all_months, default=all_months)
if not months:
    st.info(t("Elige al menos un mes.", "Choose at least one month."))
    st.stop()
orders = orders[orders["sales_month"].isin(months)]
ranking = ranking[ranking["sales_month"].isin(months)]
completed = orders[orders["status"] == "completed"]
totals = completed.groupby("channel_name")["amount_clp"].sum()
leaders = totals[totals == totals.max()].index

columns = st.columns(4)
columns[0].metric(t("Ingresos completados", "Completed revenue") + " (CLP)", f"{completed['amount_clp'].sum():,.0f}")
columns[1].metric(t("Pedidos completados", "Completed orders"), f"{len(completed)} / {len(orders)}")
columns[2].metric(t("Importe cancelado", "Canceled amount") + " (CLP)",
                  f"{orders['amount_clp'].sum() - completed['amount_clp'].sum():,.0f}")
columns[3].metric(t("Canal con más ingresos", "Top channel"), " = ".join(channel(name) for name in leaders))

names = [name for name in COLORS if name in set(orders["channel_name"])]
left, right = st.columns(2)
left.plotly_chart(bars(ranking, "sales_month", "revenue_clp", [n for n in names if n in set(ranking["channel_name"])],
                       t("Ingresos completados por mes", "Completed revenue by month")), width="stretch")
by_status = orders.groupby(["status", "channel_name"], as_index=False)["amount_clp"].sum()
by_status["label"] = by_status["status"].map({"completed": t("Completados", "Completed"),
                                              "cancelled": t("Cancelados", "Canceled"),
                                              "canceled": t("Cancelados", "Canceled")})
right.plotly_chart(bars(by_status, "label", "amount_clp", names,
                        t("Importe por estado del pedido", "Amount by order status")), width="stretch")

st.subheader(t("Resultado de la consulta", "Query result"))
table = ranking.assign(channel_name=ranking["channel_name"].map(channel))
table.columns = t(["Mes", "Canal", "Pedidos", "Ingresos (CLP)", "Posición"],
                  ["Month", "Channel", "Orders", "Revenue (CLP)", "Rank"])
st.dataframe(table, hide_index=True, width="stretch")

with st.expander(t("Consulta SQL", "SQL query")):
    st.code((ROOT / "sql/02_monthly_sales.sql").read_text(encoding="utf-8"), language="sql")
with st.expander(t("Ejecución en Amazon Athena", "Amazon Athena run")):
    st.table(pd.DataFrame({
        t("Dato", "Item"): t(["Fecha y región", "ID de la consulta", "Motor", "Datos leídos", "Tiempo total"],
                             ["Date and region", "Query ID", "Engine", "Data scanned", "Total time"]),
        t("Valor", "Value"): ["2027-01-01, us-east-2", "d92f4d94-a842-4314-80dd-ac148af8fa22",
                              "Athena engine version 3", "468 bytes", "905 ms"]}).set_index(t("Dato", "Item")))
