# Model card for the XGBoost retail sales forecaster

Franklin Ramos · v1.0 · March 2026 · MIT  
Model card format from Mitchell et al. (2019). [Google Model Cards](https://modelcards.withgoogle.com/about)

## Data and intended use

The model estimates daily unit sales by store and product family over 15 days. The processed Corporación Favorita data covers January 2013 to August 2017, with 2,947,428 rows, 54 stores and 33 product families.

The processed table has 27 columns. The modeling notebook selects a subset that includes past sales and transactions, calendar variables, oil price, store type and cluster, product family, and promotions.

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

The documented environment uses XGBoost 2.x. The notebook configures it with `tree_method='hist'` and `device='cuda'`. It fits `log1p(sales)` using the default regression objective (`reg:squarederror`) and sets a learning rate of 0.03 rather than the 0.3 previously listed. For dashboard predictions, the notebook clips negative log-scale predictions to 0 and applies `expm1`.

| Evaluation | Metric | Value |
|------------|--------|-------|
| Last 15 days | RMSLE | 0.40 |
| Last 15 days | WAPE | 16.9% |
| 30-day run | Validation RMSE on the log scale | 0.5925 |

The log for the 30-day run includes boosting round 1,277. The 15-day experiment uses a single chronological holdout.

## Limitations

The holdout covers known stores and families in Ecuador. The model estimates units, and the dashboard displays saved predictions without testing inventory decisions or horizons beyond 15 days. The preprocessing shifts historical rolling windows by 16 observations, but fills missing transaction features with store averages before the temporal split.

The notebook does not substantiate the earlier ~83% accuracy interpretation, the lag-7 baseline of ~31% WAPE and ~45% improvement, or the segment estimates of ~11% for Grocery & Cleaning, ~15% for Beverages & Produce, ~28% for Automotive & Books, and ~22% for holidays. It also does not measure a promotional bias of ~+10%, deterioration after 3 months, latency below 50 ms, or serving capacity for 54×33 combinations. A retraining threshold above 5% WAPE drift and a 7-day monitoring window were proposals with no evaluation here.

## References

- Chen, T., & Guestrin, C. (2016). *XGBoost: A Scalable Tree Boosting System*. KDD.
- [Kaggle Store Sales competition and Corporación Favorita dataset](https://www.kaggle.com/c/store-sales-time-series-forecasting)
