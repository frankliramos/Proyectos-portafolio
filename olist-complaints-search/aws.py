"""Versión en AWS: S3, Athena, Bedrock (Titan) y S3 Vectors. Consume créditos de la cuenta.

    export OLIST_BUCKET=un-nombre-unico
    python aws.py tables     # S3 + Athena: une las tablas y guarda data/review_facts.csv
    python aws.py embed      # Bedrock: guarda los vectores en data/titan.jsonl
    python aws.py vectors    # S3 Vectors: carga el índice
    python aws.py cleanup    # borra todo lo anterior en AWS
"""
import base64
import csv
import gzip
import json
import os
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import boto3
from botocore.config import Config

import complaints

REGION = os.getenv("AWS_REGION", "us-east-2")
BUCKET = os.getenv("OLIST_BUCKET", "")
DATABASE = "olist_complaints"
INDEX = "reviews"
MODEL = "amazon.titan-embed-text-v2:0"
DIMENSIONS = 1024
REQUESTS_PER_MINUTE = 570  # la cuota de una cuenta nueva es 600
WORKERS = 4
FACTS = complaints.DATA / "review_facts.csv"
VECTORS = complaints.DATA / "titan.jsonl"


def client(name):
    return boto3.client(name, region_name=REGION, config=Config(
        retries={"mode": "adaptive", "max_attempts": 10}, max_pool_connections=32))


def athena(sql, database=DATABASE):
    """Ejecuta una consulta y devuelve (ubicación del resultado, bytes leídos)."""
    service = client("athena")
    query = service.start_query_execution(
        QueryString=sql, QueryExecutionContext={"Database": database},
        ResultConfiguration={"OutputLocation": f"s3://{BUCKET}/results/"})["QueryExecutionId"]
    while True:
        execution = service.get_query_execution(QueryExecutionId=query)["QueryExecution"]
        state = execution["Status"]["State"]
        if state == "SUCCEEDED":
            return execution["ResultConfiguration"]["OutputLocation"], execution["Statistics"]["DataScannedInBytes"]
        if state in ("FAILED", "CANCELLED"):
            raise RuntimeError(execution["Status"].get("StateChangeReason", state))
        time.sleep(1)


def tables():
    complaints.download()
    s3 = client("s3")
    s3.create_bucket(Bucket=BUCKET, CreateBucketConfiguration={"LocationConstraint": REGION})
    s3.put_public_access_block(Bucket=BUCKET, PublicAccessBlockConfiguration=dict.fromkeys(
        ("BlockPublicAcls", "IgnorePublicAcls", "BlockPublicPolicy", "RestrictPublicBuckets"), True))
    athena(f"CREATE DATABASE {DATABASE}", "default")
    for table, name in complaints.FILES.items():
        # JSON y no CSV: las reseñas tienen saltos de línea y el lector de CSV de Athena no los admite.
        with open(complaints.DATA / name, encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            lines = "\n".join(json.dumps({k: v or None for k, v in row.items()}, ensure_ascii=False) for row in reader)
        s3.put_object(Bucket=BUCKET, Key=f"raw/{table}/{table}.json.gz", Body=gzip.compress(lines.encode()))
        columns = ", ".join(f"{column} string" for column in reader.fieldnames)
        athena(f"CREATE EXTERNAL TABLE {table} ({columns}) ROW FORMAT SERDE 'org.openx.data.jsonserde.JsonSerDe' "
               f"LOCATION 's3://{BUCKET}/raw/{table}/'")
    sql = (complaints.SQL / "athena_review_facts.sql").read_text().replace("{location}", f"s3://{BUCKET}/facts/")
    _, scanned = athena(sql)
    print(f"review_facts creada: Athena leyó {scanned / 1e6:.1f} MB")
    location, _ = athena("SELECT * FROM review_facts")
    s3.download_file(BUCKET, location.split("/", 3)[3], str(FACTS))


def facts():
    with FACTS.open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def titan(text, service):
    start = time.monotonic()
    response = service.invoke_model(modelId=MODEL, body=json.dumps(
        {"inputText": text, "dimensions": DIMENSIONS, "normalize": True}))
    result = json.loads(response["body"].read())
    time.sleep(max(0, WORKERS * 60 / REQUESTS_PER_MINUTE - (time.monotonic() - start)))
    return result["embedding"], result["inputTextTokenCount"]


def embed():
    """Un pedido por texto distinto. Si se interrumpe, continúa con los que falten."""
    done = set()
    if VECTORS.exists():
        with VECTORS.open(encoding="utf-8") as saved:
            done = {json.loads(line)["text"] for line in saved}
    pending = sorted({row["body"] for row in facts()} - done)
    service, tokens = client("bedrock-runtime"), 0
    with VECTORS.open("a", encoding="utf-8") as output, ThreadPoolExecutor(WORKERS) as pool:
        for text, (vector, count) in zip(pending, pool.map(lambda t: titan(t, service), pending)):
            packed = base64.b64encode(struct.pack(f"<{DIMENSIONS}f", *vector)).decode()
            output.write(json.dumps({"text": text, "vector": packed}, ensure_ascii=False) + "\n")
            tokens += count
    print(f"{len(pending)} textos, {tokens} tokens")


def saved_vectors():
    with VECTORS.open(encoding="utf-8") as saved:
        for line in saved:
            row = json.loads(line)
            yield row["text"], struct.unpack(f"<{DIMENSIONS}f", base64.b64decode(row["vector"]))


def vectors(batch=250):
    service, by_text = client("s3vectors"), dict(saved_vectors())
    service.create_vector_bucket(vectorBucketName=BUCKET)
    service.create_index(vectorBucketName=BUCKET, indexName=INDEX, dataType="float32", dimension=DIMENSIONS,
                         distanceMetric="cosine", metadataConfiguration={"nonFilterableMetadataKeys": ["body"]})
    items = [{"key": f"{row['review_id']}:{row['order_id']}", "data": {"float32": list(by_text[row["body"]])},
              "metadata": {"score": int(row["score"]), "delivery": row["delivery"], "body": row["body"],
                           **({"category": row["category"]} if row["category"] else {})}} for row in facts()]
    for i in range(0, len(items), batch):
        service.put_vectors(vectorBucketName=BUCKET, indexName=INDEX, vectors=items[i:i + batch])
    print(len(items), "vectores cargados")


def cleanup():
    """Borra el índice, las tablas y el bucket. Ignora lo que ya no exista."""
    if input(f"Borrar {BUCKET} y la base {DATABASE} en {REGION}. Escribe {BUCKET} para confirmar: ") != BUCKET:
        sys.exit("Cancelado.")
    s3, glue, store = client("s3"), client("glue"), client("s3vectors")

    def empty_bucket():
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET):
            if page.get("Contents"):
                s3.delete_objects(Bucket=BUCKET, Delete={"Objects": [{"Key": o["Key"]} for o in page["Contents"]]})

    for step, missing in (
            (lambda: store.delete_index(vectorBucketName=BUCKET, indexName=INDEX), store.exceptions.NotFoundException),
            (lambda: store.delete_vector_bucket(vectorBucketName=BUCKET), store.exceptions.NotFoundException),
            (lambda: glue.delete_database(Name=DATABASE), glue.exceptions.EntityNotFoundException),
            (empty_bucket, s3.exceptions.NoSuchBucket),
            (lambda: s3.delete_bucket(Bucket=BUCKET), s3.exceptions.NoSuchBucket)):
        try:
            step()
        except missing:
            pass
    print("Borrado.")


if __name__ == "__main__":
    steps = {"tables": tables, "embed": embed, "vectors": vectors, "cleanup": cleanup}
    if len(sys.argv) != 2 or sys.argv[1] not in steps or not BUCKET:
        sys.exit(__doc__)
    steps[sys.argv[1]]()
