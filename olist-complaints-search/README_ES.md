# ¿Por qué reclaman los clientes? Búsqueda semántica y SQL

[English version](README.md)

Este proyecto busca reclamos por su significado y los cruza con lo que pasó en cada pedido. Usa 40.950 reseñas de Olist, una plataforma brasileña de comercio electrónico. Las reseñas están en portugués y se pueden buscar en español.

**Estado** · Funciona en local con PostgreSQL y pgvector. También se ejecutó en AWS el 1 de enero de 2027 con S3, Athena, Bedrock, Aurora y S3 Vectors. Los recursos de AWS se borraron después de medir.

## Qué muestran los datos

Para cada tema se toman las 300 reseñas más cercanas a una frase en español y se revisa la entrega de esos pedidos.

| Tema | Nota media | Pedidos tarde o sin entrega |
|---|---:|---:|
| Mala atención | 1,32 | 68,3 % |
| No llegó | 1,41 | 62,0 % |
| Falta una parte | 1,61 | 29,3 % |
| Producto equivocado | 1,54 | 19,0 % |
| *Todas las reseñas* | *3,67* | *13,8 %* |
| Llegó roto | 2,02 | 9,3 % |
| Satisfecho | 4,90 | 0,3 % |

- **Mala atención:** de las 300 reseñas más cercanas por significado a este tema, el 68,3 % corresponde a pedidos atrasados o sin entrega, frente al 13,8 % del total de reseñas. El dato describe esas 300 reseñas, no todas las quejas por atención.
- **Algunos reclamos contradicen el registro:** 38 % de las reseñas del tema «No llegó» corresponde a pedidos registrados como entregados a tiempo. Ese grupo también incluye entregas parciales y reseñas de otros temas, así que habría que revisarlas.
- **Los daños no se explican por el atraso:** los pedidos de ese tema se atrasaron algo menos que el conjunto.

Son asociaciones, no prueban la causa.

## Cómo funciona

```mermaid
flowchart LR
    K[CSV de Olist] --> S3[Amazon S3] --> A[Athena: une 6 tablas] --> T[Bedrock: Titan V2]
    T --> P[Aurora PostgreSQL + pgvector]
    T --> V[S3 Vectors]
    K --> L[PostgreSQL local + pgvector]
    J[Ollama: jina] --> L
```

En local:

1. [`raw.sql`](sql/raw.sql) crea las tablas de Olist y [`review_facts.sql`](sql/review_facts.sql) une cada reseña con su pedido, producto y vendedor.
2. `jina-embeddings-v2-base-es` convierte cada texto en un vector de 768 dimensiones con Ollama, en el propio equipo.
3. [`search.sql`](sql/search.sql) combina la búsqueda por significado y por palabras (Reciprocal Rank Fusion), con filtros de nota, entrega y categoría.
4. [`themes.sql`](sql/themes.sql) agrupa las reseñas más cercanas a cada tema y resume sus pedidos.

En AWS, [`athena_review_facts.sql`](sql/athena_review_facts.sql) hace la misma unión.

## Ejecutar en local

Requisitos: Docker, Python 3.12 (versión recomendada y usada en integración continua, mínimo 3.11) y [Ollama](https://ollama.com). Los comentarios del código y la salida de los comandos están en español.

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

El comando `load` descarga el archivo de Olist desde Kaggle.

## Evaluación

El script `evaluate.py` compara el índice HNSW con la búsqueda exacta. Para cada tema mide qué proporción de las 50 reseñas más cercanas coincide con una expresión regular en portugués. Los resultados de jina se guardaron en [measurements.json](dashboard/measurements.json).

| Tema | Consulta en español | Consulta en portugués |
|---|---:|---:|
| No llegó | 0,70 | 0,64 |
| Llegó roto | 0,66 | 0,82 |
| Producto equivocado | 0,76 | 0,82 |
| Falta una parte | 1,00 | 1,00 |

En el conjunto de 40.950 reseñas, las mismas expresiones coinciden con el 10 %, 2 %, 3 % y 5 % de los textos, respectivamente.

## Aurora y S3 Vectors

Ambas bases recibieron los mismos 40.950 vectores de Titan V2 (1.024 dimensiones). Se pidieron los 50 textos más cercanos a 8 frases y se comparó el resultado con la búsqueda exacta.

| | Aurora + pgvector | S3 Vectors |
|---|---:|---:|
| Recall@50 | 1,000 | 0,989 |
| Recall@50 con filtros | 0,998 | 1,000 |
| Mediana desde mi equipo | 163 ms | 216 ms |
| Mediana con filtros | 164 ms | 219 ms |

Una consulta vacía a Aurora tardó 149 ms de ida y vuelta. La mediana registrada dentro de Aurora fue de 1,9 ms sin filtros y 2,1 ms con filtros. Los datos ocupan 518 MB en PostgreSQL.

- **Aurora** conviene si la búsqueda necesita joins, agregaciones o texto completo, como el análisis por tema.
- **S3 Vectors** conviene si solo hacen falta vecinos cercanos con filtros simples y hay pocas consultas.

### Modelo de AWS frente a modelo local

Con la misma medida de la sección anterior y consultas en español, el modelo local igualó o superó a Titan en los cuatro temas:

| Tema | jina, local | Titan V2 |
|---|---:|---:|
| No llegó | 0,70 | 0,62 |
| Llegó roto | 0,66 | 0,52 |
| Producto equivocado | 0,76 | 0,76 |
| Falta una parte | 1,00 | 0,74 |

En portugués, Titan fue mejor en dos temas: «No llegó» (0,70 frente a 0,64) y «Llegó roto» (0,98 frente a 0,82).

### Problemas encontrados

- **Saltos de línea:** el lector de CSV de Athena no los admite dentro de un campo. Las tablas se suben como JSON comprimido.
- **Índice sin usar** — PostgreSQL prefería recorrer toda la tabla. La comparación usa `random_page_cost = 1.1`.
- **Carga lenta** — `compare.py` usa formato binario y 8 conexiones para cargar los datos en Aurora.

### Repetir en AWS

Necesita AWS CLI con sesión iniciada y **consume créditos**. Aurora se crea aparte y hay que borrarla al terminar.

```bash
export OLIST_BUCKET=un-nombre-unico
python aws.py tables
python aws.py embed
python aws.py vectors
aws rds create-db-cluster --db-cluster-identifier olist-complaints \
    --engine aurora-postgresql --with-express-configuration --region us-east-2
export AURORA_HOST=...   # el campo Endpoint del clúster
export SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt
python compare.py load
python compare.py run
python aws.py cleanup    # no borra Aurora
aws rds describe-db-instances --region us-east-2 --query "DBInstances[].DBInstanceIdentifier"
aws rds delete-db-instance --db-instance-identifier INSTANCIA --skip-final-snapshot --region us-east-2
aws rds delete-db-cluster --db-cluster-identifier olist-complaints --skip-final-snapshot --region us-east-2
```

## Límites

- La expresión regular es una aproximación: no reconoce un tema expresado con otras palabras y puede contar frases que solo lo mencionan.
- Las consultas con dos ideas pueden omitir una de ellas. `compare.py` mostró que, para «Llegó roto y nadie responde», el 2 % de las 50 reseñas más cercanas con Titan menciona roturas.
- Las reseñas originales son de 2016 a 2018. Alrededor del 41 % tiene texto.
- Si un pedido tiene varios productos, se usa la categoría y el vendedor del más caro.

## Datos

[Brazilian E-Commerce Public Dataset by Olist](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), con licencia [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). El repositorio solo incluye las 1.800 reseñas que muestra el panel, en `dashboard/`, con la misma licencia. Se ocultaron los textos con correos o números de contacto.

## Panel

[![Abrir en Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://franklin-customer-complaints.streamlit.app/?lang=es)

Clona el repositorio completo para incluir `portfolio_ui/`. Ejecuta estos comandos desde la carpeta del proyecto.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Muestra los hallazgos, permite filtrar las reseñas de cada tema y presenta las mediciones de AWS. Usa datos guardados, así que no necesita PostgreSQL ni AWS. Está en español e inglés.

![Panel](../assets/proyecto7-dashboard.png)

## Estructura del proyecto

```
olist-complaints-search/
├── app.py           panel de Streamlit
├── panel/
├── complaints.py    carga, busca y resume reseñas en local
├── evaluate.py      mide la calidad de la búsqueda
├── aws.py           S3, Athena, Bedrock y S3 Vectors
├── compare.py       compara Aurora con S3 Vectors
├── dashboard/       datos que muestra el panel
├── sql/             tablas, unión, búsqueda y consultas por tema
└── tests/           pruebas de búsqueda y pruebas de AWS simuladas
```
