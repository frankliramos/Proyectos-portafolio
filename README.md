# Data science and machine learning portfolio

**[Visit the portfolio homepage](https://frankliramos.github.io/Proyectos-portafolio/)**

![Franklin Ramos. Data science and machine learning.](./docs/img/header-en.webp)

All seven projects have a dashboard you can open in the browser.

[![CI](https://github.com/frankliramos/Proyectos-portafolio/actions/workflows/ci.yml/badge.svg)](https://github.com/frankliramos/Proyectos-portafolio/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)

[Versión en español](./README_ES.md)

## Featured projects

<table>
<tr>
<td width="52%"><a href="https://franklin-customer-complaints.streamlit.app/?lang=en"><img src="./docs/img/complaints-en.webp" alt="Complaints dashboard: reviews by rating and delivery"></a></td>
<td>

### Customer complaints: vectors and SQL on AWS

**Of the 300 reviews closest to “poor service”, 68.3% belong to late or undelivered orders.**

Searches 40,950 Olist reviews by meaning and joins them with the delivery of each order. The reviews are in Portuguese and the queries in Spanish. The same search was measured on Aurora with pgvector and on S3 Vectors.

PostgreSQL, pgvector, Athena, Bedrock, Aurora, S3 Vectors

[Open dashboard](https://franklin-customer-complaints.streamlit.app/?lang=en) · [Code and method](./olist-complaints-search/README.md)

</td>
</tr>
<tr>
<td width="52%"><a href="https://franklin-semantic-search.streamlit.app/?lang=en"><img src="./docs/img/search-en.webp" alt="Search dashboard: merging the word and meaning rankings"></a></td>
<td>

### Semantic search with SQL and pgvector

**Combining words and meaning raises precision from 0.37 to 0.79.**

A single SQL query ranks 5,000 Spanish-language reviews by words and by meaning, then merges both rankings. Precision is the share of the first five results that answer the query. The relevance judgments for the 20 queries had no second review.

PostgreSQL, pgvector, Python, Ollama

[Open dashboard](https://franklin-semantic-search.streamlit.app/?lang=en) · [Code and method](./semantic-search-sql/README.md)

</td>
</tr>
<tr>
<td width="52%"><a href="https://proyectos-portafolio-fvuxxicflgewt7jxjtdzd.streamlit.app/?lang=en"><img src="./docs/img/turbofan-en.webp" alt="Engines dashboard: cycles left for the most urgent engines"></a></td>
<td>

### Turbofan predictive maintenance

**Remaining life estimates are off by 13.87 cycles on average across 100 engines.**

An LSTM network reads each engine’s sensors and estimates how many cycles it has left. It uses the NASA CMAPSS FD001 data. The evaluation covers the last observed cycle of each test engine, with an RMSE of 18.09 cycles and an R² of 0.81.

PyTorch, LSTM, scikit-learn, Docker

[Open dashboard](https://proyectos-portafolio-fvuxxicflgewt7jxjtdzd.streamlit.app/?lang=en) · [Code and method](./turbofan-predictive-maintenance/README.md)

</td>
</tr>
</table>

## Other projects

| Project | What it shows | Dashboard |
|---|---|---|
| [Sales forecasting](./sales-forecasting/README.md) | The forecast error amounts to 16.9% of sales. XGBoost forecasts 15 days of sales for 54 stores and 33 product families in Ecuador. Those same days were used for early stopping, so the score is not an independent estimate. | [Open](https://proyectos-portafolio-amcgczthtr4a7s3epewp2q.streamlit.app/?lang=en) |
| [Telecom customer churn prediction](./customer-churn-prediction/README.md) | In the high-risk group, 78.4% of customers left. XGBoost scores the risk of 1,409 test customers of a telecom company. In the low-risk group, 10.3% left. | [Open](https://proyectos-portafolio-batbljpwqey6pemu5s2dr7.streamlit.app/?lang=en) |
| [AWS sales analytics](./aws-sales-analytics/README.md) | One SQL query ranks the sales channels by monthly revenue. Example with 10 synthetic orders. The query ran on Amazon Athena and is tested locally with SQLite. | [Open](https://franklin-aws-sales.streamlit.app/?lang=en) |
| [Financial sentiment analysis](./financial-sentiment-analysis/README.md) | FinBERT versus counting words in financial headlines. Type a headline in English and compare both methods. The 10 examples are made up and too few to measure accuracy. | [Open](https://proyectos-portafolio-erzcz3etb9efmhgmw8qxep.streamlit.app/?lang=en) |

## Limitations

- The LSTM evaluation covers only the last observed cycle of each of the 100 FD001 test engines.
- Sales. Without the CSV, the public dashboard displays the validation scores hard-coded in the app. With `dashboard/data_forecast.csv` in place, it also shows daily sales and the error by store and category.
- The sentiment dashboard runs the public [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert) model (CC BY-NC-SA 4.0). Its accuracy on Financial PhraseBank is not reported because the model was trained on that data.
- The churn dashboard needs the IBM spreadsheet, saved model and preprocessing files. The retention savings it displays depend on assumptions about offer cost and success rate.
- The AWS sales dashboard uses 10 synthetic orders and repeats the Athena query with SQLite.
- The two search dashboards show saved results. Searching with new phrases requires running those projects locally.

<details>
<summary><strong>Run a dashboard locally</strong></summary>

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

</details>

<details>
<summary><strong>Repository layout</strong></summary>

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
├── docs/
└── tests/
```

</details>

## Contact and license

- Franklin.ram.riv@gmail.com
- [GitHub](https://github.com/frankliramos/Proyectos-portafolio)
- [LinkedIn](https://www.linkedin.com/in/franklin-ramos-riveros-62b70083/)

The repository uses the [MIT license](./LICENSE).

Documentation date: January 2027.
