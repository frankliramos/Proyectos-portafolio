# Data science and machine learning portfolio

Franklin Ramos

[![CI](https://github.com/frankliramos/Proyectos-portafolio/actions/workflows/ci.yml/badge.svg)](https://github.com/frankliramos/Proyectos-portafolio/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

[Versión en español](./README_ES.md)

## Projects

| Project | Dashboard | What the project covers |
|---|---|---|
| [Turbofan predictive maintenance](./turbofan-predictive-maintenance) | [![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://proyectos-portafolio-fvuxxicflgewt7jxjtdzd.streamlit.app/) | Estimates remaining useful life with an LSTM in PyTorch. NASA CMAPSS FD001 covers 200 engines, 33K+ cycles and 21 sensors. Reported results are MAE ~14.2 cycles, RMSE ~19.7 cycles and R² 0.78. |
| [Sales forecasting](./sales-forecasting) | [![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://proyectos-portafolio-amcgczthtr4a7s3epewp2q.streamlit.app/) | Uses XGBoost to forecast sales 15 days ahead by store and product family in Ecuador. The data covers 2.9M+ records, 54 stores and 33 product families. Reported validation results are RMSLE 0.40 and WAPE 16.9%. |
| [Financial sentiment analysis](./financial-sentiment-analysis) | [![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://proyectos-portafolio-erzcz3etb9efmhgmw8qxep.streamlit.app/) | Classifies financial text as positive, neutral or negative. The FinBERT model card reports 87.3% accuracy, 86.1% macro F1 and 0.94 ROC-AUC for the project based on 4,840 annotated Financial PhraseBank sentences. |
| [Telecom customer churn prediction](./customer-churn-prediction) | [![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://proyectos-portafolio-batbljpwqey6pemu5s2dr7.streamlit.app/) | Uses XGBoost to estimate churn risk in the Telco Customer Churn dataset. The project evaluates how the decision threshold affects which customers are selected for a retention offer. |
| [AWS sales analytics](./aws-sales-analytics) | [![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://franklin-aws-sales.streamlit.app/) | Ranks sales channels by monthly revenue using synthetic orders. Run on Amazon Athena and tested locally with SQLite. |
| [Semantic search with SQL and pgvector](./semantic-search-sql) | [![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://franklin-semantic-search.streamlit.app/) | Searches 5,000 Spanish-language reviews by meaning and by words in one SQL query. On 20 test queries, precision in the first 5 results was 0.79 for the combined search and 0.37 for word search alone. |
| [Customer complaints: vectors and SQL on AWS](./olist-complaints-search) | [![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://franklin-customer-complaints.streamlit.app/) | Searches 40,950 reviews by meaning and joins them with order delivery data. 68% of poor-service complaints belong to late or undelivered orders, compared with 14% overall. Compares Aurora with pgvector and S3 Vectors. |

## Limitations

- Turbofan results come from simulated engine data.
- The sales dashboard generates synthetic data for stores 1–5 when `dashboard/data_forecast.csv` is missing. The roughly 83% complement of WAPE is a different quantity from classification accuracy.
- The sentiment dashboard scores text using keyword rules. Its scores are separate from the FinBERT evaluation.
- The churn dashboard needs the saved model and preprocessing files. The retention savings it displays depend on assumptions about offer cost and success rate.
- The AWS sales dashboard uses 10 synthetic orders and repeats the Athena query with SQLite.
- The two search dashboards show saved results. Searching with new phrases requires running those projects locally.

## Run a dashboard locally

Clone the repository, then run one of these `cd` commands from the directory that contains the clone.

```bash
git clone https://github.com/frankliramos/Proyectos-portafolio.git
```

- `cd "Proyectos-portafolio/turbofan-predictive-maintenance"`
- `cd "Proyectos-portafolio/sales-forecasting"`
- `cd "Proyectos-portafolio/financial-sentiment-analysis"`
- `cd "Proyectos-portafolio/customer-churn-prediction"`
- `cd "Proyectos-portafolio/aws-sales-analytics"`
- `cd "Proyectos-portafolio/semantic-search-sql"`
- `cd "Proyectos-portafolio/olist-complaints-search"`

The generic command is `cd "[project-directory]"`. After entering the project folder, install the dependencies and start the dashboard.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`.

See the [dashboard access guide](./DASHBOARD_ACCESS.md) for setup and troubleshooting.

## Repository layout

Each project's README covers its own data, code and results.

```
Proyectos-portafolio/
├── README.md
├── README_ES.md
├── LICENSE
├── .gitignore
├── .github/workflows/ci.yml
│
├── turbofan-predictive-maintenance/
│   ├── app.py
│   ├── README.md
│   ├── MODEL_CARD.md
│   ├── data/
│   ├── models/
│   ├── notebooks/
│   ├── src/
│   ├── results/
│   ├── dashboard/
│   └── Dockerfile
│
├── sales-forecasting/
│   ├── app.py
│   ├── dashboard/app.py
│   ├── notebooks/
│   ├── src/
│   └── requirements.txt
│
├── financial-sentiment-analysis/
│   ├── app.py
│   ├── README.md
│   ├── data/
│   ├── models/
│   ├── notebooks/
│   ├── src/
│   └── results/
│
├── customer-churn-prediction/
│   ├── app.py
│   ├── README.md
│   ├── data/
│   ├── models/
│   ├── notebooks/
│   ├── src/
│   └── results/
│
├── aws-sales-analytics/
│   ├── app.py
│   ├── README.md
│   ├── athena.sh
│   ├── data/
│   └── sql/
│
├── semantic-search-sql/
│   ├── app.py
│   ├── README.md
│   ├── buscador.py
│   ├── evaluacion/
│   ├── sql/
│   └── tests/
│
├── olist-complaints-search/
│   ├── app.py
│   ├── README.md
│   ├── complaints.py
│   ├── aws.py
│   ├── dashboard/
│   ├── sql/
│   └── tests/
│
├── assets/
└── tests/test_dashboards.py
```

## Contact and license

- Franklin.ram.riv@gmail.com
- [GitHub](https://github.com/frankliramos/Proyectos-portafolio)
- [LinkedIn](https://www.linkedin.com/in/franklin-ramos-riveros-62b70083/?locale=en_US)

The repository uses the [MIT license](./LICENSE).

Documentation date: January 2027.
