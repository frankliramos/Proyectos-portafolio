# Dashboard access

[Versión en español](./DASHBOARD_ACCESS_ES.md)

## Online

| Project | Dashboard |
|---|---|
| Turbofan predictive maintenance | [Open in Streamlit](https://proyectos-portafolio-fvuxxicflgewt7jxjtdzd.streamlit.app/?lang=en) |
| Sales forecasting | [Open in Streamlit](https://proyectos-portafolio-amcgczthtr4a7s3epewp2q.streamlit.app/?lang=en) |
| Financial sentiment analysis | [Open in Streamlit](https://proyectos-portafolio-erzcz3etb9efmhgmw8qxep.streamlit.app/?lang=en) |
| Telecom customer churn prediction | [Open in Streamlit](https://proyectos-portafolio-batbljpwqey6pemu5s2dr7.streamlit.app/?lang=en) |
| Sales analytics with AWS and SQL | [Open in Streamlit](https://franklin-aws-sales.streamlit.app/?lang=en) |
| Semantic search with SQL and pgvector | [Open in Streamlit](https://franklin-semantic-search.streamlit.app/?lang=en) |
| Customer complaints: vectors and SQL on AWS | [Open in Streamlit](https://franklin-customer-complaints.streamlit.app/?lang=en) |

## Local setup

Use Git, a terminal and Python 3.12, the version used in CI. Clone the full repository to include the shared `portfolio_ui/` directory.

```bash
git clone https://github.com/frankliramos/Proyectos-portafolio.git
cd Proyectos-portafolio
```

Run the `cd` command for the project you want.

- `cd "turbofan-predictive-maintenance"`
- `cd "sales-forecasting"`
- `cd "financial-sentiment-analysis"`
- `cd "customer-churn-prediction"`
- `cd "aws-sales-analytics"`
- `cd "semantic-search-sql"`
- `cd "olist-complaints-search"`

Then install the project's dependencies and start Streamlit.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`. If Streamlit or a module is missing, rerun the install command in the chosen project folder. If the port is in use, try:

```bash
streamlit run app.py --server.port 8502
```

## Data used by the dashboards

- **Turbofan.** Select an engine (1–100) and inspect 21 sensor readings and the estimated remaining useful life.
- **Sales.** The validation export covers 54 stores and 33 product families. The public dashboard shows only the validation results, because the sales data is not published. With `dashboard/data_forecast.csv` in place, it also shows daily sales and the error by store and category.
- **Sentiment.** The panel scores individual texts and batches of headlines with FinBERT and compares the result with word lists. If the model cannot be loaded, it uses only the lists. The 10 sample headlines were made up for the demo.
- **Churn.** The panel needs the IBM spreadsheet and the model and preprocessing files identified by `models/metadata.json`. Its savings estimates describe a retention scenario.
- **AWS sales.** Filter 10 synthetic orders by month and compare channels. The ranking comes from the same SQL query that ran on Athena.
- **Semantic search.** Compare three search methods over 20 queries and change the rank fusion settings. The panel shows review identifiers, not texts.
- **Customer complaints.** Explore the 300 reviews closest to each of six topics, with their delivery data, and the measurements taken on AWS. The panel does not connect to AWS.

All seven dashboards support English and Spanish.

Franklin Ramos · [GitHub](https://github.com/frankliramos) · [Proyectos-portafolio](https://github.com/frankliramos/Proyectos-portafolio)

Documentation date: January 2027.
