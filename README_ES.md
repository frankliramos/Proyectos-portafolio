# Portafolio de ciencia de datos y aprendizaje automático

Franklin Ramos

[![CI](https://github.com/frankliramos/Proyectos-portafolio/actions/workflows/ci.yml/badge.svg)](https://github.com/frankliramos/Proyectos-portafolio/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![Licencia: MIT](https://img.shields.io/badge/Licencia-MIT-yellow.svg)](./LICENSE)

[English version](./README.md)

## Proyectos

| Proyecto | Panel | Qué hace |
|---|---|---|
| [Mantenimiento predictivo de turbofanes](./turbofan-predictive-maintenance) | [![Abrir en Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://proyectos-portafolio-fvuxxicflgewt7jxjtdzd.streamlit.app/) | Estima la vida útil restante con una LSTM en PyTorch. NASA CMAPSS FD001 reúne 200 motores, 33K+ ciclos y 21 sensores. Los resultados documentados son MAE ~14.2 ciclos, RMSE ~19.7 ciclos y R² 0.78. |
| [Pronóstico de ventas](./sales-forecasting) | [![Abrir en Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://proyectos-portafolio-amcgczthtr4a7s3epewp2q.streamlit.app/) | Usa XGBoost para pronosticar ventas a 15 días por tienda y familia de producto en Ecuador. Los datos reúnen 2.9M+ registros, 54 tiendas y 33 familias. En validación se reportan RMSLE 0.40 y WAPE 16.9%. |
| [Análisis de sentimiento financiero](./financial-sentiment-analysis) | [![Abrir en Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://proyectos-portafolio-erzcz3etb9efmhgmw8qxep.streamlit.app/) | Clasifica textos financieros como positivos, neutros o negativos. La ficha de FinBERT reporta 87.3% de exactitud, F1 macro de 86.1% y ROC-AUC de 0.94 para el proyecto basado en 4,840 frases anotadas de Financial PhraseBank. |
| [Predicción de abandono en telecomunicaciones](./customer-churn-prediction) | [![Abrir en Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://proyectos-portafolio-batbljpwqey6pemu5s2dr7.streamlit.app/) | Usa XGBoost para estimar el riesgo de abandono en el conjunto Telco Customer Churn. El proyecto evalúa cómo el umbral de decisión afecta a qué clientes se les ofrecería una acción de retención. |
| [Análisis de ventas con AWS y SQL](./aws-sales-analytics) | [![Abrir en Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://franklin-aws-sales.streamlit.app/) | Clasifica los canales por ingresos mensuales con pedidos sintéticos. La consulta se ejecutó en Amazon Athena y se prueba en local con SQLite. |
| [Búsqueda semántica con SQL y pgvector](./semantic-search-sql) | [![Abrir en Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://franklin-semantic-search.streamlit.app/) | Busca en 5.000 reseñas en español por significado y por palabras con una sola consulta SQL. En 20 consultas de prueba, la precisión en los 5 primeros resultados fue 0,79 con la búsqueda combinada y 0,37 solo con palabras. |
| [Reclamos de clientes: vectores y SQL en AWS](./olist-complaints-search) | [![Abrir en Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://franklin-customer-complaints.streamlit.app/) | Busca 40.950 reseñas por significado y las cruza con la entrega de cada pedido. El 68 % de las quejas por mala atención corresponde a pedidos atrasados o sin entrega, frente al 14 % general. Compara Aurora con pgvector y S3 Vectors. |

## Limitaciones

- Los resultados de turbofanes corresponden a motores simulados.
- El panel de ventas genera datos sintéticos para las tiendas 1–5 si falta `dashboard/data_forecast.csv`. El complemento del WAPE, aproximadamente 83%, expresa una cantidad distinta de la exactitud de clasificación.
- El panel de sentimiento aplica reglas de palabras clave. Sus puntuaciones son independientes de la evaluación de FinBERT.
- El panel de abandono requiere los archivos del modelo y del preprocesamiento. El ahorro que muestra depende de supuestos sobre el costo y la tasa de éxito de las ofertas.
- El panel de ventas en AWS usa 10 pedidos sintéticos y repite con SQLite la consulta de Athena.
- Los dos paneles de búsqueda muestran resultados guardados. Para buscar con frases nuevas hay que ejecutar esos proyectos en local.

## Ejecutar un panel en local

Clona el repositorio y ejecuta uno de estos comandos `cd` desde el directorio que contiene la copia.

```bash
git clone https://github.com/frankliramos/Proyectos-portafolio.git
```

- `cd "Proyectos-portafolio/turbofan-predictive-maintenance"`
- `cd "Proyectos-portafolio/sales-forecasting"`
- `cd "Proyectos-portafolio/financial-sentiment-analysis"`
- `cd "Proyectos-portafolio/customer-churn-prediction"`
- `cd "Proyectos-portafolio/aws-sales-analytics"`
- `cd "Proyectos-portafolio/semantic-search-sql"`
- `cd "Proyectos-portafolio/olist-complaints-search"`

El comando genérico es `cd "[directorio-del-proyecto]"`. Una vez en la carpeta del proyecto, instala las dependencias y abre el panel.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Abre `http://localhost:8501`.

La [guía de acceso a los paneles](./DASHBOARD_ACCESS.md) incluye pasos de instalación y solución de problemas.

## Estructura del repositorio

El README de cada proyecto describe sus datos, código y resultados.

```
Proyectos-portafolio/
├── README.md
├── README_ES.md
├── LICENSE
├── .gitignore
├── .github/workflows/ci.yml
│
├── turbofan-predictive-maintenance/
│   ├── app.py
│   ├── README.md
│   ├── MODEL_CARD.md
│   ├── data/
│   ├── models/
│   ├── notebooks/
│   ├── src/
│   ├── results/
│   ├── dashboard/
│   └── Dockerfile
│
├── sales-forecasting/
│   ├── app.py
│   ├── dashboard/app.py
│   ├── notebooks/
│   ├── src/
│   └── requirements.txt
│
├── financial-sentiment-analysis/
│   ├── app.py
│   ├── README.md
│   ├── data/
│   ├── models/
│   ├── notebooks/
│   ├── src/
│   └── results/
│
├── customer-churn-prediction/
│   ├── app.py
│   ├── README.md
│   ├── data/
│   ├── models/
│   ├── notebooks/
│   ├── src/
│   └── results/
│
├── aws-sales-analytics/
│   ├── app.py
│   ├── README.md
│   ├── athena.sh
│   ├── data/
│   └── sql/
│
├── semantic-search-sql/
│   ├── app.py
│   ├── README.md
│   ├── buscador.py
│   ├── evaluacion/
│   ├── sql/
│   └── tests/
│
├── olist-complaints-search/
│   ├── app.py
│   ├── README.md
│   ├── complaints.py
│   ├── aws.py
│   ├── dashboard/
│   ├── sql/
│   └── tests/
│
├── assets/
└── tests/test_dashboards.py
```

## Contacto y licencia

- Franklin.ram.riv@gmail.com
- [GitHub](https://github.com/frankliramos/Proyectos-portafolio)
- [LinkedIn](https://www.linkedin.com/in/franklin-ramos-riveros-62b70083/)

El repositorio usa la [licencia MIT](./LICENSE).

Fecha de la documentación: enero de 2027.
