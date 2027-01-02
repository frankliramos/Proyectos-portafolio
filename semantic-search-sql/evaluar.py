"""Compara tres formas de buscar con precisión en los 5 primeros resultados (P@5).

    python evaluar.py candidatos   # imprime los resultados sin marcar
    python evaluar.py exportar     # guarda las posiciones que usa el panel (app.py)
    python evaluar.py              # calcula la tabla con evaluacion/relevantes.json
"""
import json
import sys

import psycopg

import buscador

CARPETA = buscador.RAIZ / "evaluacion"
PALABRAS = """SELECT id FROM documentos, websearch_to_tsquery('spanish', %s) AS q
              WHERE coleccion = 'resenas' AND lexico @@ q ORDER BY ts_rank_cd(lexico, q) DESC, id LIMIT 5"""
SIGNIFICADO = "SELECT id FROM documentos WHERE coleccion = 'resenas' ORDER BY embedding <=> %s::vector LIMIT 5"


def resultados(conexion, consulta):
    vector = buscador.embeddings([consulta])[0]
    return {
        "palabras": [f[0] for f in conexion.execute(PALABRAS, (consulta,)).fetchall()],
        "significado": [f[0] for f in conexion.execute(SIGNIFICADO, (vector,)).fetchall()],
        "combinada": [f[0] for f in buscador.buscar(conexion, consulta, vector=vector)],
    }


def exportar(conexion, consultas):
    """Solo guarda identificadores: los textos de las reseñas no se pueden redistribuir."""
    posiciones = {}
    for consulta in consultas:
        vector = buscador.embeddings([consulta])[0]
        posiciones[consulta] = {
            "significado": [f[0] for f in conexion.execute(SIGNIFICADO.replace("LIMIT 5", "LIMIT 50"), (vector,))],
            "palabras": [f[0] for f in conexion.execute(PALABRAS.replace("LIMIT 5", "LIMIT 50"), (consulta,))]}
    (CARPETA / "posiciones.json").write_text(json.dumps(posiciones, ensure_ascii=False, indent=1) + "\n")


def precision(ids, relevantes):
    return len(set(ids) & set(relevantes)) / 5


def main():
    consultas = (CARPETA / "consultas.txt").read_text().splitlines()
    with psycopg.connect(buscador.DSN) as conexion:
        if sys.argv[1:] == ["exportar"]:
            exportar(conexion, consultas)
            return
        todos = [resultados(conexion, c) for c in consultas]
        if sys.argv[1:] == ["candidatos"]:
            for n, (consulta, r) in enumerate(zip(consultas, todos)):
                print(f"\n== {n} {consulta}")
                for ident in sorted(set(sum(r.values(), []))):
                    texto = conexion.execute("SELECT texto FROM documentos WHERE id = %s", (ident,)).fetchone()[0]
                    print(ident[3:], texto[:110])
            return
    relevantes = json.loads((CARPETA / "relevantes.json").read_text())
    for metodo in todos[0]:
        valores = [precision(r[metodo], relevantes[c]) for c, r in zip(consultas, todos)]
        print(f"{metodo:12} P@5 {sum(valores) / len(valores):.2f}  sin resultados: {sum(not r[metodo] for r in todos)}")


if __name__ == "__main__":
    main()
