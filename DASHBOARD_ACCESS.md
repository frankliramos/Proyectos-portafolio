# Dashboard access / Acceso a los paneles

## English

### Online

| Project | Dashboard |
|---|---|
| Turbofan predictive maintenance | [Open in Streamlit](https://proyectos-portafolio-fvuxxicflgewt7jxjtdzd.streamlit.app/) |
| Sales forecasting | [Open in Streamlit](https://proyectos-portafolio-amcgczthtr4a7s3epewp2q.streamlit.app/) |
| Financial sentiment analysis | [Open in Streamlit](https://proyectos-portafolio-erzcz3etb9efmhgmw8qxep.streamlit.app/) |
| Telecom customer churn prediction | [Open in Streamlit](https://proyectos-portafolio-batbljpwqey6pemu5s2dr7.streamlit.app/) |
| Sales analytics with AWS and SQL | [Open in Streamlit](https://franklin-aws-sales.streamlit.app/) |
| Semantic search with SQL and pgvector | [Open in Streamlit](https://franklin-semantic-search.streamlit.app/) |
| Customer complaints: vectors and SQL on AWS | [Open in Streamlit](https://franklin-customer-complaints.streamlit.app/) |

### Local setup

Use Git and a terminal. The repository uses Python 3.12 in CI. The sales and sentiment project documentation lists Python 3.8+.

```bash
git clone https://github.com/frankliramos/Proyectos-portafolio.git
cd Proyectos-portafolio
```

Run the `cd` command for the project you want.

- `cd "turbofan-predictive-maintenance"`
- `cd "sales-forecasting"`
- `cd "financial-sentiment-analysis"`
- `cd "customer-churn-prediction"`
- `cd "aws-sales-analytics"`
- `cd "semantic-search-sql"`
- `cd "olist-complaints-search"`

Then install the project's dependencies and start Streamlit.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`. If Streamlit or a module is missing, rerun the install command in the chosen project folder. If the port is in use, try:

```bash
streamlit run app.py --server.port 8502
```

### Data used by the dashboards

- **Turbofan.** Select an engine (1–100) and inspect 21 sensor readings and the estimated remaining useful life.
- **Sales.** The project covers 54 stores and 33 product families. If `dashboard/data_forecast.csv` is missing, the panel generates a 15-day example for stores 1–5.
- **Sentiment.** The panel uses keyword rules for individual texts and batches of sample headlines.
- **Churn.** The panel needs the model and preprocessing files identified by `models/metadata.json`. Its savings estimates describe a retention scenario.
- **AWS sales.** Filter 10 synthetic orders by month and compare channels. The ranking comes from the same SQL query that ran on Athena.
- **Semantic search.** Compare three search methods over 20 queries and change the rank fusion settings. The panel shows review identifiers, not texts.
- **Customer complaints.** Explore the 300 reviews closest to each of six topics, with their delivery data, and the measurements taken on AWS. The panel does not connect to AWS.

The last three dashboards are available in English and Spanish from the sidebar.

## Español

### En línea

| Proyecto | Panel |
|---|---|
| Mantenimiento predictivo de turbofanes | [Abrir en Streamlit](https://proyectos-portafolio-fvuxxicflgewt7jxjtdzd.streamlit.app/) |
| Pronóstico de ventas | [Abrir en Streamlit](https://proyectos-portafolio-amcgczthtr4a7s3epewp2q.streamlit.app/) |
| Análisis de sentimiento financiero | [Abrir en Streamlit](https://proyectos-portafolio-erzcz3etb9efmhgmw8qxep.streamlit.app/) |
| Predicción de abandono en telecomunicaciones | [Abrir en Streamlit](https://proyectos-portafolio-batbljpwqey6pemu5s2dr7.streamlit.app/) |
| Análisis de ventas con AWS y SQL | [Abrir en Streamlit](https://franklin-aws-sales.streamlit.app/) |
| Búsqueda semántica con SQL y pgvector | [Abrir en Streamlit](https://franklin-semantic-search.streamlit.app/) |
| Reclamos de clientes: vectores y SQL en AWS | [Abrir en Streamlit](https://franklin-customer-complaints.streamlit.app/) |

### Instalación local

Usa Git y una terminal. El repositorio usa Python 3.12 en integración continua. La documentación de ventas y sentimiento indica Python 3.8+.

```bash
git clone https://github.com/frankliramos/Proyectos-portafolio.git
cd Proyectos-portafolio
```

Ejecuta el comando `cd` del proyecto que quieras abrir.

- `cd "turbofan-predictive-maintenance"`
- `cd "sales-forecasting"`
- `cd "financial-sentiment-analysis"`
- `cd "customer-churn-prediction"`
- `cd "aws-sales-analytics"`
- `cd "semantic-search-sql"`
- `cd "olist-complaints-search"`

Después instala las dependencias del proyecto e inicia Streamlit.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Abre `http://localhost:8501`. Si falta Streamlit o algún módulo, vuelve a instalar las dependencias desde la carpeta del proyecto. Si el puerto está ocupado, usa:

```bash
streamlit run app.py --server.port 8502
```

### Datos de los paneles

- **Turbofanes.** Selecciona un motor (1–100) para consultar 21 lecturas de sensores y la estimación de vida útil restante.
- **Ventas.** El proyecto abarca 54 tiendas y 33 familias de productos. Si falta `dashboard/data_forecast.csv`, el panel genera un ejemplo de 15 días para las tiendas 1–5.
- **Sentimiento.** El panel aplica reglas de palabras clave a textos individuales y lotes de titulares de ejemplo.
- **Abandono.** El panel requiere el modelo y los archivos de preprocesamiento indicados en `models/metadata.json`. El ahorro estimado corresponde a un escenario de retención.
- **Ventas en AWS.** Filtra 10 pedidos sintéticos por mes y compara los canales. El ranking sale de la misma consulta SQL que se ejecutó en Athena.
- **Búsqueda semántica.** Compara tres formas de buscar con 20 consultas y cambia los ajustes de la fusión de rankings. El panel muestra identificadores de reseñas, no textos.
- **Reclamos de clientes.** Explora las 300 reseñas más cercanas a cada uno de seis temas, con los datos de entrega, y las mediciones hechas en AWS. El panel no se conecta a AWS.

Los tres últimos paneles están en español e inglés; el idioma se elige en la barra lateral.

Franklin Ramos · [GitHub](https://github.com/frankliramos) · [Proyectos-portafolio](https://github.com/frankliramos/Proyectos-portafolio)

Documentation date / Fecha de la documentación: January 2027 / enero de 2027.
