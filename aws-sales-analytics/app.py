"""Panel de ventas por canal. Ejecuta la misma consulta SQL que se usó en Amazon Athena."""
import sqlite3
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT = next(p for p in Path(__file__).resolve().parents if (p / "panel").is_dir())
SHARED = next(p for p in PROJECT.parents if (p / "portfolio_ui").is_dir())
if str(SHARED) not in sys.path:
    sys.path.insert(0, str(SHARED))

import portfolio_ui as ui  # noqa: E402

ATHENA_RUN = {
    "date_region": "2027-01-01, us-east-2",
    "query_id": "d92f4d94-a842-4314-80dd-ac148af8fa22",
    "engine": "Athena engine version 3",
    "scanned": "468 bytes",
    "time": "905 ms",
}

lang = ui.start("aws_sales", "Ventas por canal con AWS y SQL", "Sales by channel with AWS and SQL",
                ":material/shopping_cart:")


@st.cache_data(show_spinner=False)
def load():
    orders = pd.read_csv(PROJECT / "data/orders/orders.csv")
    channels = pd.read_csv(PROJECT / "data/channels/channels.csv")
    sql = (PROJECT / "sql/02_monthly_sales.sql").read_text(encoding="utf-8")
    with sqlite3.connect(":memory:") as connection:
        orders.to_sql("orders", connection, index=False)
        channels.to_sql("channels", connection, index=False)
        ranking = pd.read_sql_query(sql, connection)
    merged = orders.merge(channels, on="channel_id").sort_values("order_id")
    return {
        "orders": [
            {
                "order_id": int(row.order_id),
                "order_date": str(row.order_date),
                "channel_id": str(row.channel_id),
                "channel_name": str(row.channel_name),
                "status": str(row.status),
                "amount_clp": int(row.amount_clp),
            }
            for row in merged.itertuples(index=False)
        ],
        "channels": [
            {"channel_id": str(row.channel_id), "channel_name": str(row.channel_name)}
            for row in channels.itertuples(index=False)
        ],
        "ranking": [
            {
                "sales_month": str(row.sales_month),
                "channel_name": str(row.channel_name),
                "completed_orders": int(row.completed_orders),
                "revenue_clp": int(row.revenue_clp),
                "revenue_rank": int(row.revenue_rank),
            }
            for row in ranking.itertuples(index=False)
        ],
        "sql": sql,
        "athena": ATHENA_RUN,
    }


ui.show("aws_sales", lang, PROJECT / "panel", source="aws-sales-analytics", data=load())
