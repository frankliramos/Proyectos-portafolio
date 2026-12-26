"""Necesita la base levantada (docker compose up -d). No usa el modelo: los vectores son fijos."""
import json

import psycopg
import pytest

import buscador


def vector(posicion):
    return json.dumps([1.0 if i == posicion else 0.0 for i in range(768)])


@pytest.fixture
def conexion():
    try:
        con = psycopg.connect(buscador.DSN, connect_timeout=3)
    except psycopg.OperationalError:
        pytest.skip("base de datos no disponible")
    con.execute((buscador.RAIZ / "sql" / "schema.sql").read_text())
    for ident, texto, estrellas, pos in [("a", "el paquete llegó roto", 1, 0), ("b", "excelente calidad", 5, 1),
                                         ("c", "tardó mucho en llegar", 2, 2)]:
        con.execute("INSERT INTO documentos (coleccion, id, texto, estrellas, embedding) VALUES ('prueba', %s, %s, %s, %s::vector)",
                    (ident, texto, estrellas, vector(pos)))
    yield con
    con.rollback()
    con.close()


def test_leer_resenas_convierte_la_nota():
    fila = next(buscador.leer_resenas([json.dumps({"id": "x", "text": "Malo\n\nmuy malo", "label": 0})]))
    assert fila == ("x", "Malo muy malo", 1)


def test_filtro_de_estrellas(conexion):
    ids = [f[0] for f in buscador.buscar(conexion, "calidad", "prueba", maximo=2, vector=vector(1))]
    assert "b" not in ids and set(ids) == {"a", "c"}


def test_coincidir_por_significado_y_palabras_queda_primero(conexion):
    assert buscador.buscar(conexion, "roto", "prueba", vector=vector(0))[0][0] == "a"
