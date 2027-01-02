"""Necesita la base levantada (docker compose up -d). No usa el modelo ni los datos de Olist."""
import json
import os
import sys
from pathlib import Path

import psycopg
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import complaints  # noqa: E402


def vector(position):
    return json.dumps([1.0 if i == position else 0.0 for i in range(768)])


@pytest.fixture(scope="module")
def test_dsn():
    """Base aparte: las pruebas nunca tocan los datos cargados."""
    try:
        admin = psycopg.connect(complaints.DSN, connect_timeout=3, autocommit=True)
    except psycopg.OperationalError:
        if os.getenv("CI"):
            raise  # en la CI, saltarse las pruebas ocultaría un fallo
        pytest.skip("base de datos no disponible")
    with admin:
        admin.execute("DROP DATABASE IF EXISTS olist_test")
        admin.execute("CREATE DATABASE olist_test")
        yield psycopg.conninfo.make_conninfo(complaints.DSN, dbname="olist_test")
        admin.execute("DROP DATABASE olist_test")


@pytest.fixture
def connection(test_dsn):
    con = psycopg.connect(test_dsn)
    for name in ("reviews.sql", "raw.sql", "review_facts.sql"):
        con.execute((complaints.SQL / name).read_text())
    for ident, score, body, delivery, days, category, position in [
            ("a", 1, "não recebi o produto", "tarde", 9, "toys", 0),
            ("b", 1, "não chegou", "sin entrega", None, "toys", 0),
            ("c", 5, "chegou antes do prazo", "a tiempo", -5, "garden", 1),
            ("d", 2, "veio quebrado", "a tiempo", -2, None, 2)]:
        con.execute("INSERT INTO reviews VALUES (%s, %s, %s, %s, %s, %s, '2018-01-01', 'SP', %s, 's', 10, %s::vector)",
                    (ident, ident, score, body, delivery, days, category, vector(position)))
    yield con
    con.rollback()
    con.close()


def test_search_filters_by_score_and_delivery(connection):
    rows = complaints.search(connection, "produto", max_score=2, delivery="a tiempo", vector=vector(0))
    assert [row[5] for row in rows] == ["veio quebrado"]


def test_matching_meaning_and_words_ranks_first(connection):
    rows = complaints.search(connection, "quebrado", vector=vector(2))
    assert rows[0][5] == "veio quebrado"


def test_themes_compare_with_all_reviews(connection):
    rows = {row[0]: row for row in complaints.themes(connection, {"No llegó": ""}, size=2, vectors=[vector(0)])}
    assert rows["No llegó"][1:] == (2, 1, 100, 9)
    assert rows["(todas las reseñas)"][1:4] == (4, pytest.approx(2.25), 50)


def test_review_facts_keep_one_row_per_review(connection):
    connection.execute("""
        INSERT INTO raw.customers VALUES ('c', 'u', '1', 'x', 'SP');
        INSERT INTO raw.orders VALUES ('late', 'c', 'delivered', NULL, NULL, NULL, '2018-01-12 10:00', '2018-01-10'),
            ('same_day', 'c', 'delivered', NULL, NULL, NULL, '2018-01-10 23:00', '2018-01-10'),
            ('lost', 'c', 'shipped', NULL, NULL, NULL, NULL, '2018-01-10');
        INSERT INTO raw.order_items VALUES ('late', 1, 'p', 'cheap', NULL, 5, 1), ('late', 2, 'p', 'main', NULL, 20, 1);
        INSERT INTO raw.order_reviews VALUES ('r', 'late', 1, NULL, E'veio\n\ntarde', '2018-01-13', NULL),
            ('r', 'same_day', 5, NULL, 'bom', '2018-01-11', NULL), ('s', 'lost', 1, NULL, 'cadê?', '2018-01-11', NULL),
            ('t', 'lost', 1, NULL, '  ', '2018-01-11', NULL);""")
    rows = connection.execute("""SELECT order_id, body, delivery, delay_days, seller_id, order_price
                                 FROM raw.review_facts ORDER BY order_id""").fetchall()
    assert rows == [("late", "veio tarde", "tarde", 2, "main", 25), ("lost", "cadê?", "sin entrega", None, None, None),
                    ("same_day", "bom", "a tiempo", 0, None, None)]
