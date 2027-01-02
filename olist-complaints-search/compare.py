"""Compara PostgreSQL con pgvector y S3 Vectors usando los mismos vectores de Titan.

    export TITAN_DATABASE_URL=...   # base vacía; sin esta variable se usa Aurora (AURORA_HOST)
    export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt   # para verificar el certificado de Aurora
    python compare.py load
    python compare.py run
"""
import json
import os
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from decimal import Decimal

import boto3
import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector

import aws
import complaints
import evaluate

SIZE = evaluate.SIZE
CONNECTIONS = 8
BROKEN = evaluate.CASES["Llegó roto"][2]
COMPOUND = "llegó roto y nadie responde"
FILTERED = """SELECT review_id, order_id, body FROM reviews WHERE score <= 2 AND delivery = 'a tiempo'
              ORDER BY embedding <=> %s::vector LIMIT %s"""
S3_FILTER = {"$and": [{"score": {"$lte": 2}}, {"delivery": {"$eq": "a tiempo"}}]}


def connect():
    # prepare_threshold=None: un plan guardado ignoraría los cambios de enable_indexscan.
    url = os.getenv("TITAN_DATABASE_URL")
    if url:
        return psycopg.connect(url, autocommit=True, prepare_threshold=None)
    host = os.environ["AURORA_HOST"]
    token = boto3.client("rds", region_name=aws.REGION).generate_db_auth_token(host, 5432, "postgres")
    return psycopg.connect(host=host, user="postgres", dbname="postgres", password=token, autocommit=True,
                           prepare_threshold=None, sslmode="verify-full", sslrootcert="system")


def load():
    """Copia en binario y en paralelo: con una sola conexión, la subida a Aurora era muy lenta."""
    by_text = dict(aws.saved_vectors())
    rows = [(row["review_id"], row["order_id"], int(row["score"]), row["body"], row["delivery"],
             int(row["delay_days"]) if row["delay_days"] else None, date.fromisoformat(row["reviewed_on"]),
             row["state"], row["category"] or None, row["seller_id"] or None,
             Decimal(row["order_price"]) if row["order_price"] else None, Vector(list(by_text[row["body"]])))
            for row in aws.facts()]
    with connect() as connection:
        connection.execute((complaints.SQL / "reviews.sql").read_text().replace(
            "vector(768)", f"vector({aws.DIMENSIONS})"))
        connection.execute("TRUNCATE reviews")
        columns = [c.name for c in connection.execute("SELECT * FROM reviews LIMIT 0").description][:-1]

        def copy_part(part):
            with connect() as own:
                register_vector(own)
                with own.cursor().copy(f"COPY reviews ({', '.join(columns)}) FROM STDIN (FORMAT binary)") as copy:
                    copy.set_types(["text", "text", "int2", "text", "text", "int4", "date", "text", "text", "text",
                                    "numeric", "vector"])
                    for row in part:
                        copy.write_row(row)

        with ThreadPoolExecutor(CONNECTIONS) as pool:
            list(pool.map(copy_part, [rows[i::CONNECTIONS] for i in range(CONNECTIONS)]))
        connection.execute("SET maintenance_work_mem = '512MB'")
        connection.execute((complaints.SQL / "indexes.sql").read_text())
        print(connection.execute("SELECT count(*) FROM reviews").fetchone()[0], "reseñas cargadas")


def timed(function, repeat=5):
    """Último resultado y mediana en milisegundos; la primera llamada no cuenta."""
    function()
    times = []
    for _ in range(repeat):
        start = time.perf_counter()
        result = function()
        times.append(1000 * (time.perf_counter() - start))
    return result, statistics.median(times)


def s3_query(service, vector, **options):
    found = service.query_vectors(vectorBucketName=aws.BUCKET, indexName=aws.INDEX, topK=SIZE, returnMetadata=True,
                                  queryVector={"float32": list(vector)}, **options)["vectors"]
    return [item["metadata"]["body"] for item in found]


def run():
    with_s3 = "--no-s3" not in sys.argv
    bedrock, store = aws.client("bedrock-runtime"), aws.client("s3vectors")
    recalls, times = {}, {}

    def note(name, exact, found, elapsed):
        recalls.setdefault(name, []).append(len(set(exact) & set(found)) / len(set(exact)))
        times.setdefault(name, []).append(elapsed)

    with connect() as connection:
        def postgres(sql, vector):
            return [row[2] for row in connection.execute(sql, (json.dumps(vector), SIZE))]

        def share(pattern, texts):
            return connection.execute("SELECT avg((b ~* %s)::int) FROM unnest(%s::text[]) b",
                                      (pattern, texts)).fetchone()[0]

        connection.execute("SET hnsw.ef_search = 100")
        # Con 1.024 dimensiones, el costo por defecto (4) hace que PostgreSQL recorra toda la tabla.
        connection.execute("SET random_page_cost = 1.1")
        connection.execute("SET hnsw.iterative_scan = strict_order")
        print(f"tema | español P@{SIZE} | portugués P@{SIZE}")
        for theme, (spanish, portuguese, pattern) in evaluate.CASES.items():
            shares = []
            for phrase in (spanish, portuguese):
                vector, _ = aws.titan(phrase, bedrock)
                for label, sql, options in (("", evaluate.NEAREST, {}),
                                            (" con filtro", FILTERED, {"filter": S3_FILTER})):
                    connection.execute("SET enable_indexscan = off")
                    exact = postgres(sql, vector)
                    connection.execute("SET enable_indexscan = on")
                    note("pgvector" + label, exact, *timed(lambda: postgres(sql, vector)))
                    if with_s3:
                        note("S3 Vectors" + label, exact, *timed(lambda: s3_query(store, vector, **options)))
                    if not label:
                        shares.append(share(pattern, exact))
            print(f"{theme} | {shares[0]:.2f} | {shares[1]:.2f}")
        vector, _ = aws.titan(COMPOUND, bedrock)
        connection.execute("SET enable_indexscan = off")
        texts = postgres(evaluate.NEAREST, vector)
        print(f"«{COMPOUND}»: {share(BROKEN, texts):.2f} de las {SIZE} menciona roturas; las 3 primeras:",
              *texts[:3], sep="\n  ")
        _, network = timed(lambda: connection.execute("SELECT 1").fetchone())
        print(f"\nmotor | recall@{SIZE} | mediana ms (ida y vuelta a la base: {network:.0f} ms)")
        for name in sorted(recalls):
            print(f"{name} | {statistics.mean(recalls[name]):.3f} | {statistics.median(times[name]):.0f}")
        print("Tamaño en PostgreSQL:", connection.execute(
            "SELECT pg_size_pretty(pg_total_relation_size('reviews'))").fetchone()[0])


if __name__ == "__main__":
    steps = {"load": load, "run": run}
    if len(sys.argv) < 2 or sys.argv[1] not in steps:
        sys.exit(__doc__)
    steps[sys.argv[1]]()
