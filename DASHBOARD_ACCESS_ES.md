# Acceso a los paneles

[English version](./DASHBOARD_ACCESS.md)

## En línea

| Proyecto | Panel |
|---|---|
| Mantenimiento predictivo de turbofanes | [Abrir en Streamlit](https://proyectos-portafolio-fvuxxicflgewt7jxjtdzd.streamlit.app/?lang=es) |
| Pronóstico de ventas | [Abrir en Streamlit](https://proyectos-portafolio-amcgczthtr4a7s3epewp2q.streamlit.app/?lang=es) |
| Análisis de sentimiento financiero | [Abrir en Streamlit](https://proyectos-portafolio-erzcz3etb9efmhgmw8qxep.streamlit.app/?lang=es) |
| Predicción de abandono en telecomunicaciones | [Abrir en Streamlit](https://proyectos-portafolio-batbljpwqey6pemu5s2dr7.streamlit.app/?lang=es) |
| Análisis de ventas con AWS y SQL | [Abrir en Streamlit](https://franklin-aws-sales.streamlit.app/?lang=es) |
| Búsqueda semántica con SQL y pgvector | [Abrir en Streamlit](https://franklin-semantic-search.streamlit.app/?lang=es) |
| Reclamos de clientes: vectores y SQL en AWS | [Abrir en Streamlit](https://franklin-customer-complaints.streamlit.app/?lang=es) |

## Instalación local

Usa Git, una terminal y Python 3.12, la versión de integración continua del repositorio. Clona el repositorio completo para incluir la carpeta compartida `portfolio_ui/`.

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

## Datos de los paneles

- **Turbofanes.** Selecciona un motor (1–100) para consultar 21 lecturas de sensores y la estimación de vida útil restante.
- **Ventas.** La exportación de validación abarca 54 tiendas y 33 familias de productos. El panel público muestra solo los resultados de la validación, porque los datos de ventas no se publican. Con `dashboard/data_forecast.csv`, muestra además las ventas diarias y el error por tienda y categoría.
- **Sentimiento.** El panel analiza textos individuales y lotes de titulares con FinBERT y compara el resultado con listas de palabras. Si el modelo no se puede cargar, usa solo las listas. Los 10 titulares de ejemplo se inventaron para la demostración.
- **Abandono.** El panel requiere el archivo de IBM, el modelo y los archivos de preprocesamiento indicados en `models/metadata.json`. El ahorro estimado corresponde a un escenario de retención.
- **Ventas en AWS.** Filtra 10 pedidos sintéticos por mes y compara los canales. El ranking sale de la misma consulta SQL que se ejecutó en Athena.
- **Búsqueda semántica.** Compara tres formas de buscar con 20 consultas y cambia los ajustes de la fusión de rankings. El panel muestra identificadores de reseñas, no textos.
- **Reclamos de clientes.** Explora las 300 reseñas más cercanas a cada uno de seis temas, con los datos de entrega, y las mediciones hechas en AWS. El panel no se conecta a AWS.

Los siete paneles permiten elegir entre español e inglés.

Franklin Ramos · [GitHub](https://github.com/frankliramos) · [Proyectos-portafolio](https://github.com/frankliramos/Proyectos-portafolio)

Fecha de la documentación: enero de 2027.
