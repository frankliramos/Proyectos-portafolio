# Retail sales forecasting

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-red.svg)](https://streamlit.io)
[![XGBoost](https://img.shields.io/badge/XGBoost-GPU-green.svg)](https://xgboost.readthedocs.io)

[Versión en español](./README_ES.md)

## Resumen en español

XGBoost pronostica 15 días de ventas para tiendas de Ecuador. Los datos procesados reúnen 2.9M+ filas y 27 columnas. En la validación de 15 días se obtuvo RMSLE ~0.40 y WAPE ~16.9%. Más detalles en [README_ES.md](./README_ES.md).

## Data and model

The Corporación Favorita dataset has 2,947,428 processed rows covering 54 stores (1-54) and 33 product families, including BEVERAGES, GROCERY, and PRODUCE. Each row records daily unit sales (`sales`) for a store (`store_nbr`) and family (`family`) on a given `date`. The model uses `onpromotion`, WTI oil prices (`dcoilwtico`), holidays, and past sales and `transactions`.

- `notebooks/01_eda_ventas.ipynb` explores seasonality, promotions, and events. The report is in `notebooks/01_eda_ventas.html`.
- `src/feature_engineering.py` builds sales lags (`sales_lag_16`, `sales_lag_21`, `sales_lag_30`), transaction lags (`trans_lag_16`, `trans_lag_21`), and rolling means (`sales_roll_mean_7/14/30` and `trans_roll_mean_7/14/28`).
- `notebooks/02_modelado_ventas.ipynb` trains XGBoost on a GPU using `reg:squarederror` on `log1p(sales)` and evaluates the last 15 days. Model inputs include `month`, `day_of_week`, `is_weekend`, `is_holiday`, `type`, and `cluster`. The processed data also includes `year`, `city`, and `state`.
- `src/predict.py` prepares a subset of test features. The model card describes the model configuration and validation. [MODEL_CARD.md](./MODEL_CARD.md)

| Metric | Value | Evaluation |
|--------|-------|------------|
| RMSLE | 0.40 | 15-day validation |
| WAPE | 16.9% | 15-day validation |
| RMSE (log) | 0.5925 | 30-day validation run, whose log includes round 1,277 |

## Run the dashboard

From `sales-forecasting/`, with Python 3.8 or later:

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
cd dashboard
streamlit run app.py
```

Open `http://localhost:8501`. The dashboard reads `dashboard/data_forecast.csv`, exported by the modeling notebook. If the CSV is missing, `app.py` displays synthetic data. Select a store and family to compare observed and predicted sales, see WAPE and bias for the selection, and inspect daily predictions.

![Sales forecasting dashboard](../assets/proyecto2-dashboard.png)

The original checkout commands used an earlier folder name. From `dashboard/`, the dependency command is `pip install -r ../requirements.txt`.

```bash
git clone https://github.com/frankliramos/Proyectos-portafolio.git
cd "Proyectos-portafolio/Proyecto 2"
```

## Limitations

The dashboard shows saved predictions, and the daily table lists forecast unit sales. The notebooks do not measure inventory outcomes. The previously quoted 84% and ~83% (100% - 16.9%) are not measured accuracy scores. The notebooks also do not establish a top 5 ranking led by `sales_lag_21` (3 weeks) and `sales_roll_mean_14` (2 weeks), a 15-25% holiday increase, an oil-price correlation of -0.3 to -0.4 for discretionary goods, or reductions of 15-20% in costs, 10-12% in lost sales, and 80% in planning time.

The examples below sketch a proposed interface. The repository does not implement the `SalesPredictor` class used by `predict` and `forecast` here.

### API sketch

```python
from src.predict import SalesPredictor
from src.feature_engineering import create_date_features
import pandas as pd

predictor = SalesPredictor(model_path='models/xgboost_model.pkl')

store_data = pd.DataFrame({
    'store_nbr': [1] * 15,
    'family': ['GROCERY'] * 15,
    'date': pd.date_range('2024-01-01', periods=15)
    # ... other features
})

predictions = predictor.predict(store_data)
print(f"15-day forecast: {predictions}")
```

### Batch sketch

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

## References

1. **Competition**: Kaggle - Store Sales - Time Series Forecasting
   https://www.kaggle.com/c/store-sales-time-series-forecasting

2. **XGBoost**: Chen, T., & Guestrin, C. (2016). "XGBoost: A Scalable Tree Boosting System". KDD.

3. **Retail Forecasting**: Fildes, R., et al. (2022). "Retail Forecasting: Research and Practice". International Journal of Forecasting.

## Author

**Franklin Ramos**
- Portfolio: [GitHub Portfolio](https://github.com/frankliramos/Proyectos-portafolio)

## License

This project is part of a data science portfolio. See repository LICENSE file for details.
