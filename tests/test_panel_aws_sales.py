"""Abre el panel de ventas AWS y comprueba los datos que recibe en ambos idiomas."""
import pytest


@pytest.mark.parametrize("lang, brand", [(None, "Portafolio de datos"), ("en", "Data portfolio")])
def test_aws_sales_opens_with_published_figures(open_panel, lang, brand):
    data = open_panel("aws-sales-analytics/app.py", lang)
    panel = data["panel"]
    assert data["lang"] == (lang or "es") and brand in data["brand"]
    orders = panel["orders"]
    assert len(orders) == 10
    completed = [o for o in orders if o["status"] == "completed"]
    cancelled = [o for o in orders if o["status"] != "completed"]
    assert len(completed) == 7 and sum(o["amount_clp"] for o in completed) == 150000
    assert len(cancelled) == 3 and sum(o["amount_clp"] for o in cancelled) == 220000
    assert panel["ranking"] == [
        {"sales_month": "2026-01", "channel_name": "Online", "completed_orders": 2,
         "revenue_clp": 40000, "revenue_rank": 1},
        {"sales_month": "2026-01", "channel_name": "Tienda", "completed_orders": 1,
         "revenue_clp": 30000, "revenue_rank": 2},
        {"sales_month": "2026-02", "channel_name": "Online", "completed_orders": 2,
         "revenue_clp": 40000, "revenue_rank": 1},
        {"sales_month": "2026-02", "channel_name": "Tienda", "completed_orders": 2,
         "revenue_clp": 40000, "revenue_rank": 1},
    ]
    assert "DENSE_RANK()" in panel["sql"]
    assert panel["athena"]["query_id"] == "d92f4d94-a842-4314-80dd-ac148af8fa22"
