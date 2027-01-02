# Pronóstico de ventas minoristas

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-red.svg)](https://streamlit.io)
[![XGBoost](https://img.shields.io/badge/XGBoost-GPU-green.svg)](https://xgboost.readthedocs.io)

[English version](./README.md)

## Datos y modelo

Los datos de Corporación Favorita abarcan de enero de 2013 a agosto de 2017 y reúnen 2.947.428 filas procesadas y 27 columnas. Cada fila registra las unidades vendidas (`sales`) por tienda (`store_nbr`), familia de producto (`family`) y fecha (`date`). El modelo utiliza las promociones, el precio del petróleo WTI, los feriados y el historial de ventas y transacciones.

- `notebooks/01_eda_ventas.ipynb` explora estacionalidad, promociones y eventos. El informe está en `notebooks/01_eda_ventas.html`.
- `src/feature_engineering.py` prepara rezagos de ventas (`sales_lag_16`, `sales_lag_21`, `sales_lag_30`) y transacciones (`trans_lag_16`, `trans_lag_21`), y medias móviles (`sales_roll_mean_7/14/30` y `trans_roll_mean_7/14/28`).
- `notebooks/02_modelado_ventas.ipynb` entrena XGBoost con GPU y el objetivo `reg:squarederror` sobre `log1p(sales)` y evalúa los últimos 15 días. Entre las variables del modelo están `month`, `day_of_week`, `is_weekend`, `is_holiday`, `type` y `cluster`. La preparación también conserva `year`, `city` y `state`.
- `src/predict.py` prepara parte de las variables de prueba. La ficha del modelo detalla las métricas y la configuración. [MODEL_CARD_ES.md](./MODEL_CARD_ES.md)

| Métrica | Valor | Evaluación |
|---------|-------|------------|
| RMSLE | 0,40 | Validación de 15 días |
| WAPE | 16,9 % | Validación de 15 días |
| RMSE (log) | 0,5925 | Validación del ensayo de 30 días, cuyo registro incluye la ronda 1.277 |

## Ejecutar el panel

Clona el repositorio completo para incluir `portfolio_ui/`. Ejecuta estos comandos desde `sales-forecasting/` con Python 3.12.

```bash
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

El panel se abre en `http://localhost:8501`. Lee `dashboard/data_forecast.csv`, que exporta el notebook de modelado. Con el CSV, puedes comparar ventas y pronósticos por tienda y familia, revisar el WAPE y el sesgo y consultar las unidades previstas por día.

Sin el CSV, el panel público muestra los valores de validación fijos del código (RMSLE de 0,40 y WAPE de 16,9 %). Con `dashboard/data_forecast.csv`, muestra además las ventas diarias y el error por tienda y categoría.

![Panel de pronóstico de ventas](../assets/proyecto2-dashboard.png)

## Preparar los datos y reproducir la validación

Guarda `train.csv`, `oil.csv`, `stores.csv`, `holidays_events.csv` y `transactions.csv` de la competencia de Kaggle en `data/raw/`. Para preparar las variables de prueba con `python src/predict.py`, añade también `test.csv` a esa carpeta. Para preparar los datos de entrenamiento, ejecuta este comando desde la carpeta del proyecto.

```bash
python src/feature_engineering.py
```

El script genera `data/processed/train_features.parquet`. Ejecuta el [notebook 02](./notebooks/02_modelado_ventas.ipynb) desde `notebooks/` con CUDA para exportar las 26.730 filas de validación de 54 tiendas y 33 familias de productos a `dashboard/data_forecast.csv`. El archivo `models/xgboost_model.json` se guarda durante el ensayo de 30 días, antes de entrenar el modelo de 15 días.

## Limitaciones

XGBoost usó los mismos 15 días para la parada temprana y para calcular el RMSLE y el WAPE. Estas métricas no constituyen una evaluación independiente. El WAPE mide el error absoluto total como proporción de las ventas observadas. El panel muestra predicciones guardadas. Queda por evaluar el efecto sobre el inventario.

## Referencias

1. **Competencia**: Kaggle - Store Sales - Time Series Forecasting
   https://www.kaggle.com/c/store-sales-time-series-forecasting

2. **XGBoost**: Chen, T., & Guestrin, C. (2016). "XGBoost: A Scalable Tree Boosting System". KDD.

3. **Pronóstico Minorista**: Fildes, R., et al. (2022). "Retail Forecasting: Research and Practice". International Journal of Forecasting.

## Autor

**Franklin Ramos**
- Portafolio: [GitHub Portfolio](https://github.com/frankliramos/Proyectos-portafolio)

## Licencia

Este proyecto es parte de un portafolio de ciencia de datos. Ver archivo LICENSE del repositorio para detalles.
