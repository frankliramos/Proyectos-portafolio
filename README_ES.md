# Portafolio de ciencia de datos y aprendizaje automático

Franklin Ramos

[![CI](https://github.com/frankliramos/Proyectos-portafolio/actions/workflows/ci.yml/badge.svg)](https://github.com/frankliramos/Proyectos-portafolio/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![Licencia: MIT](https://img.shields.io/badge/Licencia-MIT-yellow.svg)](./LICENSE)

[English version](./README.md)

## Proyectos

| Proyecto | Panel | Qué hace |
|---|---|---|
| [Mantenimiento predictivo de turbofanes](./turbofan-predictive-maintenance/README_ES.md) | [![Abrir en Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://proyectos-portafolio-fvuxxicflgewt7jxjtdzd.streamlit.app/?lang=es) | La LSTM estima la vida útil restante en NASA CMAPSS FD001. En los 100 motores de prueba obtuvo MAE de 13,87 ciclos, RMSE de 18,09 ciclos y R² de 0,81. |
| [Pronóstico de ventas](./sales-forecasting/README_ES.md) | [![Abrir en Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://proyectos-portafolio-amcgczthtr4a7s3epewp2q.streamlit.app/?lang=es) | XGBoost pronostica ventas a 15 días para 54 tiendas y 33 familias de productos en Ecuador. Los mismos 15 días sirvieron para la parada temprana y para calcular el RMSLE de 0,40 y el WAPE de 16,9 %. Estas métricas no son independientes. |
| [Análisis de sentimiento financiero](./financial-sentiment-analysis/README_ES.md) | [![Abrir en Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://proyectos-portafolio-erzcz3etb9efmhgmw8qxep.streamlit.app/?lang=es) | El modelo público FinBERT clasifica titulares financieros en inglés como positivos, neutros o negativos. El panel lo compara con contar palabras de dos listas. |
| [Predicción de abandono en telecomunicaciones](./customer-churn-prediction/README_ES.md) | [![Abrir en Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://proyectos-portafolio-batbljpwqey6pemu5s2dr7.streamlit.app/?lang=es) | Usa XGBoost para estimar el riesgo de abandono en el conjunto Telco Customer Churn. El proyecto evalúa cómo el umbral de decisión afecta a qué clientes se les ofrecería una acción de retención. |
| [Análisis de ventas con AWS y SQL](./aws-sales-analytics/README_ES.md) | [![Abrir en Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://franklin-aws-sales.streamlit.app/?lang=es) | Clasifica los canales por ingresos mensuales con pedidos sintéticos. La consulta se ejecutó en Amazon Athena y se prueba en local con SQLite. |
| [Búsqueda semántica con SQL y pgvector](./semantic-search-sql/README_ES.md) | [![Abrir en Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://franklin-semantic-search.streamlit.app/?lang=es) | Busca en 5.000 reseñas en español por significado y por palabras con una sola consulta SQL. Un solo anotador evaluó la relevancia de los resultados de 20 consultas. La precisión en los 5 primeros resultados fue 0,79 con la búsqueda combinada y 0,37 solo con palabras. |
| [Reclamos de clientes: vectores y SQL en AWS](./olist-complaints-search/README_ES.md) | [![Abrir en Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://franklin-customer-complaints.streamlit.app/?lang=es) | Busca 40.950 reseñas por significado y las cruza con la entrega de cada pedido. De las 300 reseñas más cercanas por significado a «mala atención», el 68 % corresponde a pedidos atrasados o sin entrega, frente al 14 % del total de reseñas. Compara Aurora con pgvector y S3 Vectors. |

## Limitaciones

- La evaluación de la LSTM cubre solo el último ciclo observado de cada uno de los 100 motores de prueba de FD001.
- Ventas. Sin el CSV, el panel público muestra los valores de validación fijos del código. Con `dashboard/data_forecast.csv`, muestra además las ventas diarias y el error por tienda y categoría.
- El panel de sentimiento ejecuta el modelo público [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert) (CC BY-NC-SA 4.0). No se publica su exactitud en Financial PhraseBank porque el modelo se entrenó con esos datos.
- El panel de abandono requiere el archivo de IBM y los archivos del modelo y del preprocesamiento. El ahorro que muestra depende de supuestos sobre el costo y la tasa de éxito de las ofertas.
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

Desde la carpeta del proyecto, instala las dependencias e inicia el panel. Las aplicaciones comparten la carpeta `portfolio_ui/` de la raíz del repositorio.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Abre `http://localhost:8501`.

La [guía de acceso a los paneles](./DASHBOARD_ACCESS_ES.md) incluye pasos de instalación y solución de problemas.

## Estructura del repositorio

El README de cada proyecto describe sus datos, código y resultados.

```
Proyectos-portafolio/
├── README.md
├── README_ES.md
├── CONTRIBUTING.md / CONTRIBUTING_ES.md
├── DASHBOARD_ACCESS.md / DASHBOARD_ACCESS_ES.md
├── portfolio_ui/
├── LICENSE
├── .gitignore
├── .github/workflows/ci.yml
│
├── turbofan-predictive-maintenance/
│   ├── app.py
│   ├── README.md / README_ES.md
│   ├── MODEL_CARD.md / MODEL_CARD_ES.md
│   ├── panel/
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
│   ├── panel/
│   ├── dashboard/app.py
│   ├── README.md / README_ES.md
│   ├── MODEL_CARD.md / MODEL_CARD_ES.md
│   ├── notebooks/
│   ├── src/
│   └── requirements.txt
│
├── financial-sentiment-analysis/
│   ├── app.py
│   ├── README.md / README_ES.md
│   ├── MODEL_CARD.md / MODEL_CARD_ES.md
│   ├── panel/
│   ├── data/
│   ├── models/
│   ├── notebooks/
│   ├── src/
│   └── results/
│
├── customer-churn-prediction/
│   ├── app.py
│   ├── README.md / README_ES.md
│   ├── reports/
│   ├── panel/
│   ├── data/
│   ├── models/
│   ├── notebooks/
│   ├── src/
│   └── results/
│
├── aws-sales-analytics/
│   ├── app.py
│   ├── README.md / README_ES.md
│   ├── panel/
│   ├── athena.sh
│   ├── data/
│   └── sql/
│
├── semantic-search-sql/
│   ├── app.py
│   ├── README.md / README_ES.md
│   ├── panel/
│   ├── buscador.py
│   ├── evaluacion/
│   ├── sql/
│   └── tests/
│
├── olist-complaints-search/
│   ├── app.py
│   ├── README.md / README_ES.md
│   ├── panel/
│   ├── complaints.py
│   ├── aws.py
│   ├── dashboard/
│   ├── sql/
│   └── tests/
│
├── assets/
└── tests/
```

## Contacto y licencia

- Franklin.ram.riv@gmail.com
- [GitHub](https://github.com/frankliramos/Proyectos-portafolio)
- [LinkedIn](https://www.linkedin.com/in/franklin-ramos-riveros-62b70083/)

El repositorio usa la [licencia MIT](./LICENSE).

Fecha de la documentación: enero de 2027.
