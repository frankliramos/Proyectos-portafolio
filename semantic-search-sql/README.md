# Semantic search with SQL and pgvector

[Versión en español](README_ES.md)

Search engine for Spanish-language reviews that combines search by meaning (embeddings) and by words (PostgreSQL full text) in a single SQL query.

## How it works

1. Each review becomes a 768-dimension vector with `jina-embeddings-v2-base-es`, run locally with Ollama.
2. PostgreSQL stores the text, the star rating, the vector (pgvector, HNSW index) and the Spanish text index (GIN).
3. The [`sql/buscar.sql`](sql/buscar.sql) query takes the top 50 from each method and combines them with Reciprocal Rank Fusion, filtered by stars.

## Run

Requirements: Docker, Python 3.12 (recommended and used in CI, minimum 3.11) and [Ollama](https://ollama.com).

```bash
ollama pull jina/jina-embeddings-v2-base-es
docker compose up -d
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python buscador.py cargar
python buscador.py buscar "llegó roto y nadie me responde" --max 2
python -m pytest -q
```

## Data

[SetFit/amazon_reviews_multi_es](https://huggingface.co/datasets/SetFit/amazon_reviews_multi_es), validation split (5,000 reviews). The repository does not include the data; `cargar` downloads it. Its use is subject to Amazon's conditions.

## Quality of the results

20 queries were tested on the 5,000 reviews, measuring precision in the first 5 results (P@5): the share of them that is about what was asked.

| Method | P@5 | Queries without results |
|---|---|---|
| Words only (full text) | 0.37 | 5 of 20 |
| Meaning only (vectors) | 0.73 | 0 |
| Combined (RRF) | 0.79 | 0 |

Word search fails mainly because it requires every term. Combining it with search by meaning still improves the result, because it raises the reviews that match in both.

The queries and the reviews marked as relevant are in [`evaluacion/`](evaluacion/). To repeat the calculation: `python evaluar.py`.

The measurement has limits: there are few queries, the marks had no second review, and only results returned by one of the three methods were checked. One query has no relevant review among them and counts as zero in all three.

## Status and limitations

- Word search requires every term to appear, so long queries usually depend on search by meaning alone.
- The search captures the topic of the query, but not always whether the opinion is positive or negative; the star filter helps.
- The AWS version and the document and tender collections have not been built yet.

## Dashboard

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://franklin-semantic-search.streamlit.app/?lang=en)

Clone the full repository to include `portfolio_ui/`. Run these commands from the project folder.

```bash
pip install -r requirements.txt
streamlit run app.py
```

It compares the three methods query by query and lets you change the rank fusion settings. It uses saved positions, so it needs neither PostgreSQL nor Ollama. It is available in English and Spanish.

![Dashboard](../assets/proyecto6-dashboard.png)

## Project structure

```
semantic-search-sql/
├── app.py          Streamlit dashboard
├── panel/
├── buscador.py     loads and searches reviews
├── evaluar.py      measures precision and exports the dashboard data
├── evaluacion/     queries, relevance marks and ranked positions
├── sql/            schema and combined search query
└── tests/          search tests against PostgreSQL
```
