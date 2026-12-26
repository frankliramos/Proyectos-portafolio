# Búsqueda semántica con SQL y pgvector

Buscador de reseñas en español que combina búsqueda por significado (embeddings) y por palabras (texto completo de PostgreSQL) en una sola consulta SQL.

## Cómo funciona

1. Cada reseña se convierte en un vector de 768 dimensiones con `jina-embeddings-v2-base-es`, ejecutado localmente con Ollama.
2. PostgreSQL guarda el texto, la nota en estrellas, el vector (pgvector, índice HNSW) y el índice de texto en español (GIN).
3. La consulta [`sql/buscar.sql`](sql/buscar.sql) obtiene los 50 primeros de cada método y los combina con Reciprocal Rank Fusion, filtrando por estrellas.

## Ejecutar

Requisitos: Docker, Python 3.11 o superior y [Ollama](https://ollama.com).

```bash
ollama pull jina/jina-embeddings-v2-base-es
docker compose up -d
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python buscador.py cargar
python buscador.py buscar "llegó roto y nadie me responde" --max 2
python -m pytest -q
```

## Datos

[SetFit/amazon_reviews_multi_es](https://huggingface.co/datasets/SetFit/amazon_reviews_multi_es), partición de validación (5.000 reseñas). El repositorio no incluye los datos; se descargan al ejecutar `cargar`. Su uso está sujeto a las condiciones de Amazon.

## Estado y límites

- Cargar las 5.000 reseñas tomó unos 70 segundos en un equipo local; la tabla con índices ocupa 43 MB.
- La búsqueda por palabras exige que aparezcan todos los términos, así que en consultas largas suele pesar solo la búsqueda por significado.
- Falta medir la calidad de los resultados con un conjunto de consultas evaluadas.
- La versión en AWS y las colecciones de documentos y licitaciones aún no están hechas.
