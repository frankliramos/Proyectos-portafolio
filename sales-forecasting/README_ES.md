# Pronóstico de ventas minoristas

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-red.svg)](https://streamlit.io)
[![XGBoost](https://img.shields.io/badge/XGBoost-GPU-green.svg)](https://xgboost.readthedocs.io)

[English version](./README.md)

## English summary

XGBoost forecasts 15 days of daily unit sales for stores in Ecuador. The processed dataset contains 2.9M+ rows and 27 columns. The 15-day validation returned RMSLE ~0.40 and WAPE ~16.9%. See [README.md](./README.md).

## Datos y modelo

Los datos de Corporación Favorita reúnen 2,947,428 filas procesadas de 54 tiendas (1-54) y 33 familias, entre ellas BEVERAGES, GROCERY y PRODUCE. Cada fila registra las ventas diarias (`sales`) de una tienda (`store_nbr`) y familia (`family`) en una fecha (`date`). El modelo usa `onpromotion`, el precio del petróleo WTI (`dcoilwtico`), feriados y el historial de ventas y `transactions`.

- `notebooks/01_eda_ventas.ipynb` explora estacionalidad, promociones y eventos. El informe está en `notebooks/01_eda_ventas.html`.
- `src/feature_engineering.py` prepara rezagos de ventas (`sales_lag_16`, `sales_lag_21`, `sales_lag_30`) y transacciones (`trans_lag_16`, `trans_lag_21`), y medias móviles (`sales_roll_mean_7/14/30` y `trans_roll_mean_7/14/28`).
- `notebooks/02_modelado_ventas.ipynb` entrena XGBoost con GPU y el objetivo `reg:squarederror` sobre `log1p(sales)` y evalúa los últimos 15 días. Entre las variables del modelo están `month`, `day_of_week`, `is_weekend`, `is_holiday`, `type` y `cluster`. La preparación también conserva `year`, `city` y `state`.
- `src/predict.py` prepara parte de las variables de prueba. La ficha del modelo detalla las métricas y la configuración. [MODEL_CARD.md](./MODEL_CARD.md)

| Métrica | Valor | Evaluación |
|---------|-------|------------|
| RMSLE | 0.40 | Validación de 15 días |
| WAPE | 16.9% | Validación de 15 días |
| RMSE (log) | 0.5925 | Validación del ensayo de 30 días, cuyo registro incluye la ronda 1,277 |

## Ejecutar el panel

Desde `sales-forecasting/`, con Python 3.8 o superior:

```bash
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate
pip install -r requirements.txt
cd dashboard
streamlit run app.py
```

El panel se abre en `http://localhost:8501`. Lee `dashboard/data_forecast.csv`, que exporta el notebook de modelado. Si falta el CSV, `app.py` muestra datos sintéticos. El panel compara ventas y pronósticos por tienda y familia, con WAPE, sesgo y una tabla diaria de unidades previstas.

![Panel de pronóstico de ventas](../assets/proyecto2-dashboard.png)

Los comandos originales usaban otra ruta y otro nombre para el archivo de dependencias. Desde `dashboard/` también se puede usar `pip install -r ../requirements.txt`.

```bash
git clone https://github.com/frankliramos/Proyectos-portafolio.git
cd "Proyectos-portafolio/Proyecto 2"
pip install -r requirements
```

## Limitaciones

El panel muestra predicciones guardadas y la tabla diaria copia las unidades previstas. Los notebooks no miden su efecto sobre el inventario. El 84% y el ~83% (100% - 16.9%) citados como precisión no son métricas de exactitud calculadas en el notebook. Tampoco se documentan un ranking de 5 variables con `sales_lag_21` (3 semanas) y `sales_roll_mean_14` (2 semanas) a la cabeza, aumentos de 15-25% en feriados, correlaciones de -0.3 a -0.4 por el petróleo ni reducciones de 15-20% en costos, 10-12% en ventas perdidas y 80% en tiempo de planificación.

Los ejemplos siguientes son bocetos de uso. `predict` y `forecast` son llamadas propuestas para una clase `SalesPredictor` que el repositorio no implementa.

### Boceto de API

```python
from src.predict import SalesPredictor
from src.feature_engineering import create_date_features
import pandas as pd

predictor = SalesPredictor(model_path='models/xgboost_model.pkl')

store_data = pd.DataFrame({
    'store_nbr': [1] * 15,
    'family': ['GROCERY'] * 15,
    'date': pd.date_range('2024-01-01', periods=15)
    # ... otras features
})

predictions = predictor.predict(store_data)
print(f"Pronóstico de 15 días: {predictions}")
```

### Boceto por lotes

```python
stores = range(1, 55)
families = ['GROCERY', 'BEVERAGES', 'PRODUCE', ...]

results = []
for store in stores:
    for family in families:
        forecast = predictor.forecast(store, family, horizon=15)
        results.append({
            'store': store,
            'family': family,
            'predictions': forecast
        })

forecast_df = pd.DataFrame(results)
forecast_df.to_csv('inventory_plan.csv', index=False)
```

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
