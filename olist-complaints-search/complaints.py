"""Busca reclamos por significado y los cruza con lo que pasó en cada pedido.

    python complaints.py load
    python complaints.py search "el pedido nunca llegó" --max-score 2 --delivery "a tiempo"
    python complaints.py themes
    python complaints.py export   # datos del panel (app.py)
"""
import argparse
import csv
import json
import os
import re
import urllib.request
import zipfile
from pathlib import Path

import psycopg

ROOT = Path(__file__).parent
SQL = ROOT / "sql"
DATA = ROOT / "data"
DSN = os.getenv("DATABASE_URL", "postgresql://postgres:local@127.0.0.1:5434/olist")
OLLAMA = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
MODEL = "jina/jina-embeddings-v2-base-es"
SOURCE = "https://www.kaggle.com/api/v1/datasets/download/olistbr/brazilian-ecommerce"
FILES = {
    "customers": "olist_customers_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "products": "olist_products_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
}
THEMES = {
    "No llegó": "el pedido nunca llegó",
    "Llegó roto": "el producto llegó roto o dañado",
    "Producto equivocado": "me enviaron un producto distinto al que compré",
    "Falta una parte": "el pedido llegó incompleto, faltan productos",
    "Mala atención": "nadie responde mis reclamos",
    "Satisfecho": "excelente producto, llegó antes de lo esperado",
}


def embeddings(texts):
    request = urllib.request.Request(f"{OLLAMA}/api/embed", json.dumps({"model": MODEL, "input": texts}).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return [json.dumps(v) for v in json.load(response)["embeddings"]]


def download():
    if all((DATA / name).exists() for name in FILES.values()):
        return
    DATA.mkdir(exist_ok=True)
    archive, _ = urllib.request.urlretrieve(SOURCE, DATA / "olist.zip")
    with zipfile.ZipFile(archive) as content:
        for name in FILES.values():
            content.extract(name, DATA)


def load_raw(connection):
    connection.execute((SQL / "raw.sql").read_text())
    for table, name in FILES.items():
        if connection.execute(f"SELECT EXISTS (SELECT FROM raw.{table})").fetchone()[0]:
            continue
        with connection.cursor().copy(f"COPY raw.{table} FROM STDIN (FORMAT csv, HEADER)") as copy:
            copy.write((DATA / name).read_bytes())
    connection.execute((SQL / "review_facts.sql").read_text())
    connection.commit()


def load_reviews(connection, batch=128):
    """Inserta lo que falte: si se interrumpe, continúa donde quedó."""
    connection.execute((SQL / "reviews.sql").read_text())
    rows = connection.execute("""
        SELECT f.* FROM raw.review_facts f
        WHERE NOT EXISTS (SELECT FROM reviews r WHERE r.review_id = f.review_id AND r.order_id = f.order_id)
        ORDER BY f.body""").fetchall()
    for i in range(0, len(rows), batch):
        part = rows[i:i + batch]
        texts = list(dict.fromkeys(row[3] for row in part))
        vectors = dict(zip(texts, embeddings(texts), strict=True))
        with connection.cursor() as cursor:
            cursor.executemany(f"INSERT INTO reviews VALUES ({'%s, ' * len(part[0])}%s::vector)",
                               [(*row, vectors[row[3]]) for row in part])
        connection.commit()
    connection.execute((SQL / "indexes.sql").read_text())
    connection.commit()
    return len(rows)


def search(connection, query, max_score=5, delivery=None, category=None, limit=5, vector=None):
    # Sin esto, HNSW revisa 40 candidatos y los filtros pueden dejar la lista casi vacía.
    connection.execute("SET hnsw.ef_search = 100")
    connection.execute("SET hnsw.iterative_scan = strict_order")
    return connection.execute((SQL / "search.sql").read_text(), {
        "query": query, "vector": vector or embeddings([query])[0], "max_score": max_score,
        "delivery": delivery, "category": category, "limit": limit}).fetchall()


def themes(connection, phrases=THEMES, size=300, vectors=None):
    with connection.transaction():
        connection.execute("SET LOCAL enable_indexscan = off")  # vecinos exactos: aquí importa contar bien
        return connection.execute((SQL / "themes.sql").read_text(), {
            "themes": list(phrases), "vectors": vectors or embeddings(list(phrases.values())), "size": size}).fetchall()


def export(connection, size=300):
    """Guarda lo que muestra el panel: las reseñas de cada tema y los totales de todas las reseñas."""
    private = re.compile(r"@|\d[\d .()-]{6,}\d")  # correos, teléfonos y números de documento
    folder = ROOT / "dashboard"
    folder.mkdir(exist_ok=True)
    with connection.transaction(), (folder / "theme_reviews.csv").open("w", encoding="utf-8", newline="") as output:
        connection.execute("SET LOCAL enable_indexscan = off")
        writer = csv.writer(output)
        writer.writerow(["theme", "position", "score", "delivery", "delay_days", "category", "state", "body"])
        for theme, vector in zip(THEMES, embeddings(list(THEMES.values())), strict=True):
            rows = connection.execute("""SELECT score, delivery, delay_days, category, state, body FROM reviews
                                         ORDER BY embedding <=> %s::vector LIMIT %s""", (vector, size))
            for position, (*data, body) in enumerate(rows, 1):
                writer.writerow([theme, position, *data, "[texto omitido]" if private.search(body) else body])
    with (folder / "all_reviews.csv").open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["score", "delivery", "reviews"])
        writer.writerows(connection.execute(
            "SELECT score, delivery, count(*) FROM reviews GROUP BY score, delivery ORDER BY score, delivery"))


def main():
    parser = argparse.ArgumentParser(description="Reclamos de Olist: búsqueda por significado y datos del pedido")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("load")
    commands.add_parser("themes")
    commands.add_parser("export")
    s = commands.add_parser("search")
    s.add_argument("query")
    s.add_argument("--max-score", type=int, default=5)
    s.add_argument("--delivery", choices=["a tiempo", "tarde", "sin entrega"])
    s.add_argument("--category")
    args = parser.parse_args()
    with psycopg.connect(DSN) as connection:
        if args.command == "load":
            download()
            load_raw(connection)
            print(load_reviews(connection), "reseñas cargadas")
        elif args.command == "export":
            export(connection)
        elif args.command == "themes":
            print("tema | reseñas | nota media | tarde o sin entrega % | mediana de días tarde")
            for row in themes(connection):
                print(*row, sep=" | ")
        else:
            for score, delivery, days, category, seller, body, _ in search(
                    connection, args.query, args.max_score, args.delivery, args.category):
                print(f"{score}★ {delivery} ({days} días) {category} vendedor {(seller or '-')[:8]}: {body}")


if __name__ == "__main__":
    main()
