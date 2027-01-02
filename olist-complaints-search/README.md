# Why do customers complain? Semantic search and SQL

[Versión en español](README_ES.md)

This project finds complaints by meaning and joins them with what happened to each order. It uses 40,950 reviews from Olist, a Brazilian e-commerce platform. The reviews are in Portuguese and can be searched in Spanish.

**Status** · It runs locally on PostgreSQL and pgvector. It also ran on AWS on 1 January 2027 with S3, Athena, Bedrock, Aurora and S3 Vectors. The AWS resources were deleted after the measurements.

## What the data shows

For each topic, the 300 reviews closest to a Spanish phrase are selected and the delivery of those orders is checked.

| Topic | Average score | Late or undelivered orders |
|---|---:|---:|
| Poor service | 1.32 | 68.3% |
| Not received | 1.41 | 62.0% |
| Missing part | 1.61 | 29.3% |
| Wrong product | 1.54 | 19.0% |
| *All reviews* | *3.67* | *13.8%* |
| Arrived broken | 2.02 | 9.3% |
| Satisfied | 4.90 | 0.3% |

- **Poor-service complaints usually come with a delivery problem:** 68% belong to late or undelivered orders, almost five times the overall share.
- **Some complaints contradict the records:** 38% of the "Not received" reviews belong to orders recorded as delivered on time. That group also includes partial deliveries and reviews about other topics, so it would need a manual check.
- **Delays do not explain damage:** orders in that topic were late slightly less often than the whole set.

These are associations and do not prove the cause.

## How it works

```mermaid
flowchart LR
    K[Olist CSV files] --> S3[Amazon S3] --> A[Athena: joins 6 tables] --> T[Bedrock: Titan V2]
    T --> P[Aurora PostgreSQL + pgvector]
    T --> V[S3 Vectors]
    K --> L[Local PostgreSQL + pgvector]
    J[Ollama: jina] --> L
```

Locally:

1. [`raw.sql`](sql/raw.sql) creates the Olist tables and [`review_facts.sql`](sql/review_facts.sql) joins each review with its order, product and seller.
2. `jina-embeddings-v2-base-es` turns each text into a 768-dimension vector with Ollama, on the same computer.
3. [`search.sql`](sql/search.sql) combines search by meaning and by words (Reciprocal Rank Fusion), with score, delivery and category filters.
4. [`themes.sql`](sql/themes.sql) groups the reviews closest to each topic and summarizes their orders.

On AWS, [`athena_review_facts.sql`](sql/athena_review_facts.sql) performs the same join. It produced the same 40,950 rows as PostgreSQL, with no differences in any column.

## Run locally

Requirements: Docker, Python 3.11 or later and [Ollama](https://ollama.com). Code comments and command output are in Spanish.

```bash
ollama pull jina/jina-embeddings-v2-base-es
docker compose up -d
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python complaints.py load
python complaints.py search "el pedido nunca llegó" --max-score 2 --delivery "a tiempo"
python complaints.py themes
python evaluate.py
python -m pytest -q
```

`load` downloads 43 MB from Kaggle. It took about three minutes with an RTX 5070 Ti.

## Evaluation

Share of the 50 closest reviews that contain words specific to the topic, according to a Portuguese regular expression:

| Topic | Spanish query | Portuguese query | All reviews |
|---|---:|---:|---:|
| Not received | 0.70 | 0.64 | 0.10 |
| Arrived broken | 0.66 | 0.82 | 0.02 |
| Wrong product | 0.76 | 0.82 | 0.03 |
| Missing part | 1.00 | 1.00 | 0.05 |

The HNSW index returned 99.5% of the texts found by exact search, with a median of 1.7 ms compared with 134 ms. The table and its indexes take 323 MB.

## Aurora and S3 Vectors

Both databases received the same 40,950 Titan V2 vectors (1,024 dimensions). The 50 closest texts to 8 phrases were requested and compared with exact search.

| | Aurora + pgvector | S3 Vectors |
|---|---:|---:|
| Recall@50 | 1.000 | 0.989 |
| Recall@50 with filters | 0.998 | 1.000 |
| Median from my computer | 163 ms | 216 ms |
| Median with filters | 164 ms | 219 ms |
| Running cost | 0.12 USD per ACU-hour | Serverless, pay per use |

Most of that time is network: an empty query to Aurora takes 149 ms for the round trip. Inside Aurora, the search takes about 2 ms.

- **Aurora** fits when the search needs joins, aggregations or full text, as in the topic analysis.
- **S3 Vectors** fits when only nearest neighbors with simple filters are needed and queries are infrequent.

### AWS model and local model

With the same measure as above and Spanish queries, the local model matched or beat Titan in all four topics:

| Topic | jina, local | Titan V2 |
|---|---:|---:|
| Not received | 0.70 | 0.62 |
| Arrived broken | 0.66 | 0.52 |
| Wrong product | 0.76 | 0.76 |
| Missing part | 1.00 | 0.74 |

In Portuguese, Titan did better in two topics: "Not received" (0.70 compared with 0.64) and "Arrived broken" (0.98 compared with 0.82).

### Cost

The run cost less than 0.20 USD. This is an estimate based on `us-east-2` prices and measured usage: 817,563 Titan tokens, 0.2 GB in S3 Vectors and less than 1 Aurora ACU-hour.

### Problems found

- **Line breaks:** the Athena CSV reader does not accept them inside a field. The tables are uploaded as compressed JSON.
- **Unused index:** with 1,024 dimensions, PostgreSQL preferred to scan the whole table. With `random_page_cost = 1.1` it used the index, and the local search time dropped from 158 to 2 ms.
- **Slow load:** one connection uploaded 0.3 MB/s to Aurora. With binary format and 8 connections, loading and indexing took 1 min 48 s.

### Repeat on AWS

This needs a signed-in AWS CLI and **uses account credits**. Aurora is created separately and must be deleted afterwards.

```bash
export OLIST_BUCKET=a-unique-name
python aws.py tables
python aws.py embed      # one hour with the quota of a new account
python aws.py vectors
aws rds create-db-cluster --db-cluster-identifier olist-complaints \
    --engine aurora-postgresql --with-express-configuration --region us-east-2
export AURORA_HOST=...   # the cluster's Endpoint field
export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
python compare.py load
python compare.py run
python aws.py cleanup    # does not delete Aurora
aws rds describe-db-instances --region us-east-2 --query "DBInstances[].DBInstanceIdentifier"
aws rds delete-db-instance --db-instance-identifier INSTANCE --skip-final-snapshot --region us-east-2
aws rds delete-db-cluster --db-cluster-identifier olist-complaints --skip-final-snapshot --region us-east-2
```

## Limitations

- The regular expression is an approximation: it misses topics expressed in other words and can count sentences that only mention them.
- Queries with two ideas fail. "Arrived broken and nobody answers" returns reviews about unanswered messages or missing parts, but not about breakage. Titan has the same problem: 2% of the 50 closest reviews mention breakage.
- The reviews date from 2016 to 2018, and only 41% of them have text.
- When an order has several products, the category and seller of the most expensive one are used.

## Data

[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), under the [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license. The repository only includes the 1,800 reviews shown by the dashboard, in `dashboard/`, under the same license. Texts with emails or contact numbers were hidden.

## Dashboard

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://franklin-customer-complaints.streamlit.app/?lang=en)

To run it locally:

```bash
pip install -r requirements.txt
streamlit run app.py
```

It shows the findings, lets you filter the reviews of each topic and presents the AWS measurements. It uses saved data, so it needs neither PostgreSQL nor AWS. It is available in English and Spanish.

![Dashboard](../assets/proyecto7-dashboard.png)

## Project structure

```
olist-complaints-search/
├── app.py           Streamlit dashboard
├── complaints.py    loads, searches and summarizes reviews locally
├── evaluate.py      measures search quality
├── aws.py           S3, Athena, Bedrock and S3 Vectors
├── compare.py       compares Aurora with S3 Vectors
├── dashboard/       data shown by the dashboard
├── sql/             tables, join, search and topic queries
└── tests/           search tests and simulated AWS tests
```
