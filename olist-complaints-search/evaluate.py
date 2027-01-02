"""Mide la búsqueda: español contra portugués, índice contra búsqueda exacta y tamaño.

Cada consulta se compara con una expresión regular en portugués. Es una aproximación: no cuenta
las reseñas que tratan el tema con otras palabras, así que la precisión real puede ser mayor.
"""
import statistics
import time

import psycopg

import complaints

SIZE = 50
CASES = {
    "No llegó": ("el pedido nunca llegó", "o pedido nunca chegou",
                 r"n[aã]o (me )?(recebi|chegou|foi entregue|entregaram|veio)|nunca (recebi|chegou)|ainda n[aã]o"),
    "Llegó roto": ("el producto llegó roto o dañado", "o produto chegou quebrado ou danificado",
                   r"quebrad|danificad|avariad|rasgad|amassad|trincad|defeito"),
    "Producto equivocado": ("me enviaron un producto distinto al que compré",
                            "enviaram um produto diferente do que comprei",
                            r"errad|diferente|trocad|outro produto|n[aã]o (é|foi|era) o (produto )?que"),
    "Falta una parte": ("el pedido llegó incompleto, faltan productos", "o pedido chegou incompleto, faltam produtos",
                        r"falt(a|ou|am|aram|ando)|incomplet|(só|apenas|somente) (recebi|chegou|veio|um|uma|1)|parcial"),
}
NEAREST = "SELECT review_id, order_id, body FROM reviews ORDER BY embedding <=> %s::vector LIMIT %s"


def nearest(connection, vector, size, exact):
    connection.execute(f"SET enable_indexscan = {'off' if exact else 'on'}")
    connection.execute("SET hnsw.ef_search = 100")
    start = time.perf_counter()
    rows = connection.execute(NEAREST, (vector, size)).fetchall()
    return rows, 1000 * (time.perf_counter() - start)


def main():
    with psycopg.connect(complaints.DSN, autocommit=True, prepare_threshold=None) as connection:
        recalls, exact_times, index_times = [], [], []
        print(f"tema | español P@{SIZE} | portugués P@{SIZE} | frecuencia en todas las reseñas")
        for theme, (spanish, portuguese, pattern) in CASES.items():
            base = connection.execute("SELECT avg((body ~* %s)::int) FROM reviews", (pattern,)).fetchone()[0]
            shares = []
            for vector in complaints.embeddings([spanish, portuguese]):
                nearest(connection, vector, SIZE, True)  # calienta la caché para que los tiempos sean comparables
                exact, exact_ms = nearest(connection, vector, SIZE, True)
                nearest(connection, vector, SIZE, False)
                index, index_ms = nearest(connection, vector, SIZE, False)
                shares.append(connection.execute("SELECT avg((b ~* %s)::int) FROM unnest(%s::text[]) b",
                                                 (pattern, [row[2] for row in exact])).fetchone()[0])
                # Textos idénticos empatan en distancia: se compara el texto y no el identificador.
                texts = {row[2] for row in exact}
                recalls.append(len(texts & {row[2] for row in index}) / len(texts))
                exact_times.append(exact_ms)
                index_times.append(index_ms)
            print(f"{theme} | {shares[0]:.2f} | {shares[1]:.2f} | {base:.3f}")
        print(f"HNSW: recall@{SIZE} {statistics.mean(recalls):.3f}, mediana {statistics.median(index_times):.1f} ms; "
              f"exacta: {statistics.median(exact_times):.1f} ms")
        print("Tamaño de reviews con índices:", connection.execute(
            "SELECT pg_size_pretty(pg_total_relation_size('reviews')), count(*) FROM reviews").fetchone())


if __name__ == "__main__":
    main()
