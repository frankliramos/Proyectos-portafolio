# Portafolio de ciencia de datos y aprendizaje automático

**[Visitar la portada del portafolio](https://frankliramos.github.io/Proyectos-portafolio/)**

![Franklin Ramos. Ciencia de datos y aprendizaje automático.](./docs/img/header-es.webp)

Los siete proyectos tienen un panel que se puede abrir en el navegador.

[![CI](https://github.com/frankliramos/Proyectos-portafolio/actions/workflows/ci.yml/badge.svg)](https://github.com/frankliramos/Proyectos-portafolio/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![Licencia: MIT](https://img.shields.io/badge/Licencia-MIT-yellow.svg)](./LICENSE)

[English version](./README.md)

## Proyectos destacados

<table>
<tr>
<td width="52%"><a href="https://franklin-customer-complaints.streamlit.app/?lang=es"><img src="./docs/img/complaints-es.webp" alt="Panel de quejas: reseñas por nota y entrega"></a></td>
<td>

### Quejas: vectores y SQL en AWS

**De las 300 reseñas más cercanas a «mala atención», el 68,3 % son de pedidos tarde o sin entrega.**

Busca por significado en 40.950 reseñas de Olist y las cruza con la entrega de cada pedido. Las reseñas están en portugués y se consultan en español. La misma búsqueda se midió en Aurora con pgvector y en S3 Vectors.

PostgreSQL, pgvector, Athena, Bedrock, Aurora, S3 Vectors

[Abrir el panel](https://franklin-customer-complaints.streamlit.app/?lang=es) · [Código y método](./olist-complaints-search/README_ES.md)

</td>
</tr>
<tr>
<td width="52%"><a href="https://franklin-semantic-search.streamlit.app/?lang=es"><img src="./docs/img/search-es.webp" alt="Panel de búsqueda: unión de los rankings por palabras y por significado"></a></td>
<td>

### Búsqueda semántica con SQL y pgvector

**Combinar palabras y significado sube la precisión de 0,37 a 0,79.**

Una sola consulta SQL ordena 5.000 reseñas en español por palabras y por significado, y une los dos resultados. La precisión mide cuántos de los cinco primeros responden a la consulta. Las marcas de relevancia de las 20 consultas no tuvieron una segunda revisión.

PostgreSQL, pgvector, Python, Ollama

[Abrir el panel](https://franklin-semantic-search.streamlit.app/?lang=es) · [Código y método](./semantic-search-sql/README_ES.md)

</td>
</tr>
<tr>
<td width="52%"><a href="https://proyectos-portafolio-fvuxxicflgewt7jxjtdzd.streamlit.app/?lang=es"><img src="./docs/img/turbofan-es.webp" alt="Panel de motores: ciclos restantes de los motores más urgentes"></a></td>
<td>

### Mantenimiento predictivo de turbofanes

**La estimación de vida útil se desvía 13,87 ciclos de media en 100 motores.**

Una red LSTM lee los sensores de cada motor y estima cuántos ciclos le quedan. Usa los datos FD001 de NASA CMAPSS. La evaluación cubre el último ciclo observado de cada motor de prueba, con RMSE de 18,09 ciclos y R² de 0,81.

PyTorch, LSTM, scikit-learn, Docker

[Abrir el panel](https://proyectos-portafolio-fvuxxicflgewt7jxjtdzd.streamlit.app/?lang=es) · [Código y método](./turbofan-predictive-maintenance/README_ES.md)

</td>
</tr>
</table>

## Otros proyectos

| Proyecto | Qué muestra | Panel |
|---|---|---|
| [Pronóstico de ventas](./sales-forecasting/README_ES.md) | El error del pronóstico equivale al 16,9 % de las ventas. XGBoost pronostica 15 días de ventas para 54 tiendas y 33 familias de productos en Ecuador. Esos mismos días sirvieron para la parada temprana, así que la medida no es independiente. | [Abrir](https://proyectos-portafolio-amcgczthtr4a7s3epewp2q.streamlit.app/?lang=es) |
| [Predicción de abandono en telecomunicaciones](./customer-churn-prediction/README_ES.md) | En el grupo de riesgo alto abandonó el 78,4 % de los clientes. XGBoost estima el riesgo de 1.409 clientes de prueba de una empresa de telecomunicaciones. En el grupo de riesgo bajo abandonó el 10,3 %. | [Abrir](https://proyectos-portafolio-batbljpwqey6pemu5s2dr7.streamlit.app/?lang=es) |
| [Análisis de ventas con AWS y SQL](./aws-sales-analytics/README_ES.md) | Una consulta SQL ordena los canales por ingresos de cada mes. Ejemplo con 10 pedidos sintéticos. La consulta se ejecutó en Amazon Athena y se prueba en local con SQLite. | [Abrir](https://franklin-aws-sales.streamlit.app/?lang=es) |
| [Análisis de sentimiento financiero](./financial-sentiment-analysis/README_ES.md) | FinBERT frente a contar palabras en titulares financieros. Escribe un titular en inglés y compara los dos métodos. Los 10 ejemplos son inventados y muy pocos para medir la exactitud. | [Abrir](https://proyectos-portafolio-erzcz3etb9efmhgmw8qxep.streamlit.app/?lang=es) |

## Limitaciones

- La evaluación de la LSTM cubre solo el último ciclo observado de cada uno de los 100 motores de prueba de FD001.
- Ventas. Sin el CSV, el panel público muestra los valores de validación fijos del código. Con `dashboard/data_forecast.csv`, muestra además las ventas diarias y el error por tienda y categoría.
- El panel de sentimiento ejecuta el modelo público [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert) (CC BY-NC-SA 4.0). No se publica su exactitud en Financial PhraseBank porque el modelo se entrenó con esos datos.
- El panel de abandono requiere el archivo de IBM y los archivos del modelo y del preprocesamiento. El ahorro que muestra depende de supuestos sobre el costo y la tasa de éxito de las ofertas.
- El panel de ventas en AWS usa 10 pedidos sintéticos y repite con SQLite la consulta de Athena.
- Los dos paneles de búsqueda muestran resultados guardados. Para buscar con frases nuevas hay que ejecutar esos proyectos en local.

<details>
<summary><strong>Ejecutar un panel en local</strong></summary>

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

</details>

<details>
<summary><strong>Estructura del repositorio</strong></summary>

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
├── docs/
└── tests/
```

</details>

## Contacto y licencia

- Franklin.ram.riv@gmail.com
- [GitHub](https://github.com/frankliramos/Proyectos-portafolio)
- [LinkedIn](https://www.linkedin.com/in/franklin-ramos-riveros-62b70083/)

El repositorio usa la [licencia MIT](./LICENSE).

Fecha de la documentación: enero de 2027.
