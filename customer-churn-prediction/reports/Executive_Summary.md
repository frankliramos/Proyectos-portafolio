# Telecom customer churn prediction

[Versión en español](./Executive_Summary_ES.md)

## Executive summary

The model ranks customers by their risk of leaving to help the retention team prioritize outreach. Evaluation used a stratified 20% test set after excluding `Churn Score`, `CLTV`, `Churn Label` and `Churn Reason` to prevent target leakage.

## The problem

The dataset has a churn rate of 26.54%. Each departure reduces recurring revenue and replacing a customer incurs acquisition costs. Customers who left accounted for about USD 139,130.85 in monthly charges.

## Approach

The XGBoost model estimates each customer's probability of leaving. The pipeline groups customers into low, medium and high risk, measures feature importance using gain and SHAP, and estimates net campaign savings under explicit assumptions.

## Unverified savings scenario

Annualized net savings range from **−12,222.60 to +17,369.91 USD**, so the campaign could lose money. The scenario assumes that 15–35% of contacted customers stay and that each offer costs 10–25% of the monthly charge. Costs apply to every offer, including those sent to false positives. Annualization assumes the same net result for 12 months.

The ranges come from low-quality sources (GrowSurf, Paylode) and remain unverified.

## Reasons for leaving

A count of `Churn Reason` in the IBM spreadsheet shows the three most frequent reasons among the 1,869 customers who left.

1. Attitude of the support staff (10.3%).
2. A competitor offered higher download speeds (10.1%).
3. A competitor offered more data (8.7%).

## Model performance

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

## Risk segments

The test set contained 882 low-risk, 402 medium-risk and 125 high-risk customers.

## Most important features

- Highest gain for `Contract_Month-to-month` (91.2156), `Online Security_No` (26.3041) and `Internet Service_Fiber optic` (20.4171).
- Highest mean absolute SHAP values on the test set for `Contract_Month-to-month` (0.6555), `Tenure Months` (0.3947) and `Dependents_No` (0.3643).

See [metrics.json](../results/metrics.json) for the full rankings and results.

## Retention ideas by segment

These are proposed actions.

- **High risk** — Call within 48 hours, offer a discounted annual contract and provide priority technical support.
- **Medium risk** — Email exclusive benefits and a short satisfaction survey to identify problems.
- **Low risk** — Offer a loyalty program and additional services.

## Reproduction

The Python pipeline in `src/` trains XGBoost with early stopping on validation. Run these commands from the project directory.

```bash
python -m pip install -r requirements.txt   # pins xgboost==3.1.3
python -m src.pipeline
```

## Limitations

- At the chosen threshold, most customers who leave go undetected.
- The savings scenario relies on unverified assumptions.
- The data covers a single snapshot of one dataset.
