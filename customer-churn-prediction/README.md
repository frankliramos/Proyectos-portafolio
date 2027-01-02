# Customer Churn Prediction – Telecom

[Versión en español](README_ES.md)

A churn model for a telecom company, built with XGBoost on the IBM Telco Customer Churn dataset. It ranks customers by their risk of leaving, shows which variables drive that risk, and puts a rough number on what a retention campaign could save or lose.

## The problem

Churn eats into recurring revenue and every lost customer has to be replaced at a cost. The aim here is to rank customers so a retention team can start with the ones most likely to leave.

## Data

- Source: IBM Telco Customer Churn (Excel file, 7,043 customers)
- Target: `Churn Value`
- Features: contract, tenure, charges, services and demographics
- `Churn Score`, `CLTV`, `Churn Label` and `Churn Reason` are dropped because they leak the target. A test checks this (`tests/test_leakage.py`).

### When the prediction is made

IBM documents the snapshot as the end of fiscal Q3, without giving a year. `Tenure Months` and `Total Charges` are calculated up to that date, so scoring a customer at some other point in time would make those two inputs incomparable with the training data. Source: [IBM Community, Telco customer churn (2019)](https://community.ibm.com/community/user/blogs/steven-macko/2019/07/11/telco-customer-churn-1113).

## Method

- The data is split 60/20/20 into train, validation and test, stratified by churn. The number of boosting rounds is chosen with early stopping on validation. The test set is used once, at the end.
- XGBoost is compared against a logistic regression and a dummy classifier using 5-fold cross-validation repeated twice.
- Confidence intervals come from a bootstrap on the test set.
- The decision threshold is picked on the validation set by maximizing expected benefit, using explicit assumptions about offer cost and success rate.
- Variable importance is reported by gain and with SHAP.

## Results (20% test set)

- ROC-AUC **0.8566** (95% CI 0.8363–0.8765), PR-AUC **0.6711**, Brier score **0.1324**.
- Precision@10% is **78.01%** among the 141 highest-risk customers.
- At the chosen threshold (**0.7368**) recall is **21.66%** and precision **81.82%**: the model catches **81 of the 374** customers who left.

Cross-validation (5 folds × 2 repeats, mean ± standard deviation):

| Model | ROC-AUC | PR-AUC |
| --- | ---: | ---: |
| XGBoost | 0.8622 ± 0.0108 | 0.6850 ± 0.0210 |
| Logistic regression | 0.8582 ± 0.0099 | 0.6765 ± 0.0208 |
| Dummy classifier | 0.5000 ± 0.0000 | 0.2654 ± 0.0001 |

XGBoost is only slightly better than logistic regression, and the gap is smaller than the standard deviation of either metric. On this dataset the simpler model would be a perfectly reasonable choice.

### Savings: an unverified scenario, not a result

Depending on the assumptions, the annualized net savings range from **−12,222.60 to +17,369.91 USD**, so the campaign could just as well lose money. The scenario assumes that 15–35% of the contacted customers are retained and that each offer costs 10–25% of the monthly charge, including offers sent to false positives. These ranges come from low-quality sources (GrowSurf, Paylode) and I have not verified them.

Full numbers are in [`results/metrics.json`](results/metrics.json).

## Project structure

```
customer-churn-prediction/
├── app.py            Streamlit app
├── panel/            interface files
├── notebooks/        exploratory analysis
├── reports/          executive summary in both languages
├── results/          metrics.json written by the pipeline
├── src/              data loading, preprocessing, modeling, business metrics
└── tests/            leakage check and a pipeline smoke test
```

## Running it

Clone the full repository to include `portfolio_ui/`. Place the IBM spreadsheet in `data/raw/Telco_customer_churn.xlsx`.

```bash
python -m pip install -r requirements.txt   # pins xgboost==3.1.3
python -m src.pipeline                      # trains and writes models/ and results/
python -m pytest -q tests
streamlit run app.py
```

[Executive summary](./reports/Executive_Summary.md)

## Limitations

- Recall at the chosen threshold is low: most customers who leave are not flagged.
- One snapshot of one dataset, with no information about when the data was collected beyond the quarter.
- The business assumptions behind the savings scenario are not verified.
