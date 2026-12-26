"""Buscador semántico de reseñas sobre PostgreSQL y pgvector.

    python buscador.py cargar
    python buscador.py buscar "llegó roto y nadie responde" --max 2
"""
import argparse
import json
import os
import urllib.request
from pathlib import Path

import psycopg

RAIZ = Path(__file__).parent
DSN = os.getenv("DATABASE_URL", "postgresql://postgres:local@127.0.0.1:5433/busqueda")
OLLAMA = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
MODELO = "jina/jina-embeddings-v2-base-es"
DATOS = "https://huggingface.co/datasets/SetFit/amazon_reviews_multi_es/resolve/main/validation.jsonl"


def embeddings(textos):
    pedido = urllib.request.Request(f"{OLLAMA}/api/embed", json.dumps({"model": MODELO, "input": textos}).encode(),
                                    {"Content-Type": "application/json"})
    with urllib.request.urlopen(pedido, timeout=600) as respuesta:
        return [json.dumps(v) for v in json.load(respuesta)["embeddings"]]


def leer_resenas(lineas):
    for linea in lineas:
        r = json.loads(linea)
        yield r["id"], " ".join(r["text"].split()), int(r["label"]) + 1  # label 0-4 -> 1-5 estrellas


def cargar(conexion, coleccion="resenas", lote=64):
    archivo = RAIZ / "datos" / "resenas.jsonl"
    if not archivo.exists():
        archivo.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(DATOS, archivo)
    filas = list(leer_resenas(archivo.read_text(encoding="utf-8").splitlines()))
    conexion.execute((RAIZ / "sql" / "schema.sql").read_text())
    for i in range(0, len(filas), lote):
        parte = filas[i:i + lote]
        with conexion.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO documentos (coleccion, id, texto, estrellas, embedding) VALUES (%s, %s, %s, %s, %s::vector) "
                "ON CONFLICT DO NOTHING",
                [(coleccion, *fila, vector) for fila, vector in zip(parte, embeddings([f[1] for f in parte]))])
        conexion.commit()
    return len(filas)


def buscar(conexion, consulta, coleccion="resenas", minimo=1, maximo=5, limite=5, vector=None):
    return conexion.execute((RAIZ / "sql" / "buscar.sql").read_text(), {
        "consulta": consulta, "vector": vector or embeddings([consulta])[0], "coleccion": coleccion,
        "min": minimo, "max": maximo, "limite": limite}).fetchall()


def main():
    parser = argparse.ArgumentParser(description="Buscador semántico de reseñas")
    ordenes = parser.add_subparsers(dest="orden", required=True)
    ordenes.add_parser("cargar")
    b = ordenes.add_parser("buscar")
    b.add_argument("consulta")
    b.add_argument("--min", type=int, default=1)
    b.add_argument("--max", type=int, default=5)
    args = parser.parse_args()
    with psycopg.connect(DSN) as conexion:
        if args.orden == "cargar":
            print(cargar(conexion), "reseñas procesadas")
        else:
            for ident, estrellas, texto, puntaje in buscar(conexion, args.consulta, minimo=args.min, maximo=args.max):
                print(f"{estrellas}★  {puntaje:.4f}  {ident}  {texto[:160]}")


if __name__ == "__main__":
    main()
