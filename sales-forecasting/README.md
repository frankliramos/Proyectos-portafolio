# Retail sales forecasting

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-red.svg)](https://streamlit.io)
[![XGBoost](https://img.shields.io/badge/XGBoost-GPU-green.svg)](https://xgboost.readthedocs.io)

[Versión en español](./README_ES.md)

## Data and model

The Corporación Favorita data spans January 2013 to August 2017 and contains 2,947,428 processed rows and 27 columns. Each row records unit sales (`sales`) by store (`store_nbr`), product family (`family`) and date (`date`). The model uses promotions, WTI oil prices, holidays and past sales and transactions.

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

Clone the full repository to include `portfolio_ui/`. Run these commands from `sales-forecasting/` with Python 3.12.

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`. The dashboard reads `dashboard/data_forecast.csv`, exported by the modeling notebook. With the CSV, you can compare actual and forecast sales by store and family, review WAPE and bias, and inspect daily forecasts.

Without the CSV, the public dashboard displays the validation scores hard-coded in the app (RMSLE 0.40 and WAPE 16.9%). With `dashboard/data_forecast.csv` in place, it also shows daily sales and the error by store and category.

![Sales forecasting dashboard](../assets/proyecto2-dashboard.png)

## Prepare the data and reproduce validation

Place `train.csv`, `oil.csv`, `stores.csv`, `holidays_events.csv` and `transactions.csv` from the Kaggle competition in `data/raw/`. To prepare test features with `python src/predict.py`, also place `test.csv` in that directory. To prepare the training data, run this command from the project directory.

```bash
python src/feature_engineering.py
```

The script creates `data/processed/train_features.parquet`. Run [notebook 02](./notebooks/02_modelado_ventas.ipynb) from `notebooks/` with CUDA to export the 26,730 validation rows for 54 stores and 33 product families to `dashboard/data_forecast.csv`. The notebook saves `models/xgboost_model.json` during the 30-day run, before fitting the 15-day model.

## Limitations

XGBoost used the same 15 days for early stopping and for computing RMSLE and WAPE. These scores do not provide an independent evaluation. WAPE measures total absolute error as a share of observed sales. The dashboard displays saved predictions. Inventory outcomes remain untested.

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
