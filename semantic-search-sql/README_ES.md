# Búsqueda semántica con SQL y pgvector

[English version](README.md)

Buscador de reseñas en español que combina búsqueda por significado (embeddings) y por palabras (texto completo de PostgreSQL) en una sola consulta SQL.

## Cómo funciona

1. Cada reseña se convierte en un vector de 768 dimensiones con `jina-embeddings-v2-base-es`, ejecutado localmente con Ollama.
2. PostgreSQL guarda el texto, la nota en estrellas, el vector (pgvector, índice HNSW) y el índice de texto en español (GIN).
3. La consulta [`sql/buscar.sql`](sql/buscar.sql) obtiene los 50 primeros de cada método y los combina con Reciprocal Rank Fusion, filtrando por estrellas.

## Ejecutar

Requisitos: Docker, Python 3.12 (versión recomendada y usada en integración continua, mínimo 3.11) y [Ollama](https://ollama.com).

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

## Calidad de los resultados

Se probaron 20 consultas sobre las 5.000 reseñas y se midió la precisión en los 5 primeros resultados (P@5): qué parte de ellos trata de lo que se preguntó.

| Método | P@5 | Consultas sin resultados |
|---|---|---|
| Solo palabras (texto completo) | 0,37 | 5 de 20 |
| Solo significado (vectores) | 0,73 | 0 |
| Combinada (RRF) | 0,79 | 0 |

La búsqueda por palabras falla sobre todo porque exige todos los términos. Combinarla con la de significado mejora el resultado aun así, porque sube las reseñas que coinciden en ambas.

Las consultas y las reseñas marcadas como relevantes están en [`evaluacion/`](evaluacion/). Para repetir el cálculo: `python evaluar.py`.

La medición tiene límites: son pocas consultas, las marcas no tienen una segunda revisión y solo se revisaron los resultados que alguno de los tres métodos devolvió. Una consulta no tiene ninguna reseña relevante entre ellos y cuenta como cero en los tres.

## Estado y límites

- La búsqueda por palabras exige que aparezcan todos los términos, así que en consultas largas suele pesar solo la búsqueda por significado.
- La búsqueda capta el tema de la consulta, pero no siempre si la opinión es positiva o negativa; el filtro por estrellas ayuda.
- La versión en AWS y las colecciones de documentos y licitaciones aún no están hechas.

## Panel

[![Abrir en Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://franklin-semantic-search.streamlit.app/?lang=es)

Clona el repositorio completo para incluir `portfolio_ui/`. Ejecuta estos comandos desde la carpeta del proyecto.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Compara los tres métodos consulta por consulta y permite cambiar los ajustes de la fusión de rankings. Usa posiciones guardadas, así que no necesita PostgreSQL ni Ollama. Está en español e inglés.

![Panel](../assets/proyecto6-dashboard.png)

## Estructura del proyecto

```
semantic-search-sql/
├── app.py          panel de Streamlit
├── panel/
├── buscador.py     carga y busca reseñas
├── evaluar.py      mide la precisión y exporta los datos del panel
├── evaluacion/     consultas, marcas de relevancia y posiciones
├── sql/            esquema y consulta de búsqueda combinada
└── tests/          pruebas de la búsqueda con PostgreSQL
```
