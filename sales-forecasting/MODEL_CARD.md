# Model card for the XGBoost retail sales forecaster

[Versión en español](./MODEL_CARD_ES.md)

Franklin Ramos · v1.0 · March 2026 · MIT  
Model card format from Mitchell et al. (2019). [Google Model Cards](https://modelcards.withgoogle.com/about)

## Data and intended use

The model estimates daily unit sales by store and product family over 15 days. [Notebook 02](./notebooks/02_modelado_ventas.ipynb) reports 2,947,428 processed rows.

The validation export covers 54 stores and 33 product families. The processed table has 27 columns. The modeling notebook selects a subset that includes past sales and transactions, calendar variables, oil price, store type and cluster, product family, and promotions.

| Input group | Columns |
|-------------|---------|
| Sales lags | `sales_lag_16`, `sales_lag_21`, `sales_lag_30` |
| Sales rolling means | `sales_roll_mean_7`, `sales_roll_mean_14`, `sales_roll_mean_30` |
| Transaction lags | `trans_lag_16`, `trans_lag_21` |
| Transaction rolling means | `trans_roll_mean_7`, `trans_roll_mean_14`, `trans_roll_mean_28` |
| Calendar and oil | `month`, `day_of_week`, `is_weekend`, `is_holiday`, `dcoilwtico` |
| Store and product | `store_nbr`, `type`, `cluster`, `family`, `onpromotion` |

The table also includes `year`, `city` and `state`, which are outside the model's input list.

## Training and validation

The 15-day run fits `log1p(sales)` with XGBoost using `tree_method='hist'`, `device='cuda'`, learning rate 0.03 and maximum depth 10. The model uses the same final 15 days for early stopping and for computing RMSLE and WAPE. These scores do not provide an independent evaluation. The notebook clips negative log-scale predictions to 0 and applies `expm1` to recover units.

| Evaluation | Metric | Value |
|------------|--------|-------|
| Last 15 days | RMSLE | 0.40 |
| Last 15 days | WAPE | 16.9% |
| 30-day run | Validation RMSE on the log scale | 0.5925 |

The log for the 30-day run includes boosting round 1,277. The 15-day experiment uses a single chronological holdout.

## Limitations

The holdout covers stores and families in Ecuador. The model estimates units, and the dashboard displays saved predictions without testing inventory decisions or horizons beyond 15 days. The preprocessing shifts historical rolling windows by 16 observations, but fills missing transaction features with store averages before the temporal split.

Without the CSV, the public dashboard displays the validation scores hard-coded in the app (RMSLE 0.40 and WAPE 16.9%). With `dashboard/data_forecast.csv` in place, it also shows daily sales and the error by store and category.

## References

- Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. KDD.
- [Kaggle Store Sales competition and Corporación Favorita dataset](https://www.kaggle.com/c/store-sales-time-series-forecasting)
