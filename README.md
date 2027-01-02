# Data science and machine learning portfolio

Franklin Ramos

[![CI](https://github.com/frankliramos/Proyectos-portafolio/actions/workflows/ci.yml/badge.svg)](https://github.com/frankliramos/Proyectos-portafolio/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

[Versión en español](./README_ES.md)

## Projects

| Project | Dashboard | What the project covers |
|---|---|---|
| [Turbofan predictive maintenance](./turbofan-predictive-maintenance/README.md) | [![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://proyectos-portafolio-fvuxxicflgewt7jxjtdzd.streamlit.app/?lang=en) | An LSTM estimates remaining useful life on NASA CMAPSS FD001. On the 100 test engines, it achieved an MAE of 13.87 cycles, an RMSE of 18.09 cycles and an R² of 0.81. |
| [Sales forecasting](./sales-forecasting/README.md) | [![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://proyectos-portafolio-amcgczthtr4a7s3epewp2q.streamlit.app/?lang=en) | XGBoost forecasts sales 15 days ahead for 54 stores and 33 product families in Ecuador. The same 15 days served for early stopping and scoring, so the RMSLE of 0.40 and WAPE of 16.9% are not independent estimates. |
| [Financial sentiment analysis](./financial-sentiment-analysis/README.md) | [![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://proyectos-portafolio-erzcz3etb9efmhgmw8qxep.streamlit.app/?lang=en) | The public FinBERT model classifies English financial headlines as positive, neutral or negative. The dashboard compares it with counting words from two lists. |
| [Telecom customer churn prediction](./customer-churn-prediction/README.md) | [![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://proyectos-portafolio-batbljpwqey6pemu5s2dr7.streamlit.app/?lang=en) | Uses XGBoost to estimate churn risk in the Telco Customer Churn dataset. The project evaluates how the decision threshold affects which customers are selected for a retention offer. |
| [AWS sales analytics](./aws-sales-analytics/README.md) | [![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://franklin-aws-sales.streamlit.app/?lang=en) | Ranks sales channels by monthly revenue using synthetic orders. Run on Amazon Athena and tested locally with SQLite. |
| [Semantic search with SQL and pgvector](./semantic-search-sql/README.md) | [![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://franklin-semantic-search.streamlit.app/?lang=en) | Searches 5,000 Spanish-language reviews by meaning and by words in one SQL query. One annotator judged relevance for 20 test queries. Precision in the first 5 results was 0.79 for the combined search and 0.37 for word search alone. |
| [Customer complaints: vectors and SQL on AWS](./olist-complaints-search/README.md) | [![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://franklin-customer-complaints.streamlit.app/?lang=en) | Searches 40,950 reviews by meaning and joins them with order delivery data. Of the 300 reviews closest in meaning to “poor service”, 68% belong to late or undelivered orders, compared with 14% of all reviews. Compares Aurora with pgvector and S3 Vectors. |

## Limitations

- The LSTM evaluation covers only the last observed cycle of each of the 100 FD001 test engines.
- Sales. Without the CSV, the public dashboard displays the validation scores hard-coded in the app. With `dashboard/data_forecast.csv` in place, it also shows daily sales and the error by store and category.
- The sentiment dashboard runs the public [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert) model (CC BY-NC-SA 4.0). Its accuracy on Financial PhraseBank is not reported because the model was trained on that data.
- The churn dashboard needs the IBM spreadsheet, saved model and preprocessing files. The retention savings it displays depend on assumptions about offer cost and success rate.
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

From the project folder, install the dependencies and start the dashboard. The apps share the `portfolio_ui/` directory at the repository root.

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
├── CONTRIBUTING.md / CONTRIBUTING_ES.md
├── DASHBOARD_ACCESS.md / DASHBOARD_ACCESS_ES.md
├── portfolio_ui/
├── LICENSE
├── .gitignore
├── .github/workflows/ci.yml
│
├── turbofan-predictive-maintenance/
│   ├── app.py
│   ├── README.md / README_ES.md
│   ├── MODEL_CARD.md / MODEL_CARD_ES.md
│   ├── panel/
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
│   ├── panel/
│   ├── dashboard/app.py
│   ├── README.md / README_ES.md
│   ├── MODEL_CARD.md / MODEL_CARD_ES.md
│   ├── notebooks/
│   ├── src/
│   └── requirements.txt
│
├── financial-sentiment-analysis/
│   ├── app.py
│   ├── README.md / README_ES.md
│   ├── MODEL_CARD.md / MODEL_CARD_ES.md
│   ├── panel/
│   ├── data/
│   ├── models/
│   ├── notebooks/
│   ├── src/
│   └── results/
│
├── customer-churn-prediction/
│   ├── app.py
│   ├── README.md / README_ES.md
│   ├── reports/
│   ├── panel/
│   ├── data/
│   ├── models/
│   ├── notebooks/
│   ├── src/
│   └── results/
│
├── aws-sales-analytics/
│   ├── app.py
│   ├── README.md / README_ES.md
│   ├── panel/
│   ├── athena.sh
│   ├── data/
│   └── sql/
│
├── semantic-search-sql/
│   ├── app.py
│   ├── README.md / README_ES.md
│   ├── panel/
│   ├── buscador.py
│   ├── evaluacion/
│   ├── sql/
│   └── tests/
│
├── olist-complaints-search/
│   ├── app.py
│   ├── README.md / README_ES.md
│   ├── panel/
│   ├── complaints.py
│   ├── aws.py
│   ├── dashboard/
│   ├── sql/
│   └── tests/
│
├── assets/
└── tests/
```

## Contact and license

- Franklin.ram.riv@gmail.com
- [GitHub](https://github.com/frankliramos/Proyectos-portafolio)
- [LinkedIn](https://www.linkedin.com/in/franklin-ramos-riveros-62b70083/)

The repository uses the [MIT license](./LICENSE).

Documentation date: January 2027.
