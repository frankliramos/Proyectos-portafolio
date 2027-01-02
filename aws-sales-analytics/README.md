# Sales analysis by channel with AWS and SQL

[Versión en español](README_ES.md)

Which channel earned the most revenue each month? The query joins orders with a channel catalog, counts completed sales, adds their amounts in Chilean pesos and assigns a monthly rank. Canceled orders are excluded and tied channels share the same rank.

**Validation** · The query ran on Amazon Athena on 1 January 2027 and returned the four expected rows. It is also tested locally with SQLite.

**AWS workflow** · Amazon S3 stores the CSV files, AWS Glue Data Catalog holds the schema and Amazon Athena runs the SQL query on the files.

## Data

| File | Content |
|---|---|
| [orders.csv](data/orders/orders.csv) | 10 synthetic orders with ISO date (YYYY-MM-DD), channel, status and whole amount in CLP |
| [channels.csv](data/channels/channels.csv) | Catalog of 3 channels with unique identifiers |

## Run on Athena

The [athena.sh](athena.sh) script uses Bash and AWS CLI v2. From this folder you can review the commands without an account or credentials. Replace the example name with your own bucket.

```bash
bash athena.sh --dry-run example-sales us-east-2
```

`--dry-run` only prints the commands. `QUERY_EXECUTION_ID` stands for the identifier that Athena would return for each query.

### Budget and estimated cost

Before running it, open **Billing and Cost Management → Budgets**. Create a monthly cost budget of 1 USD with an email alert at 80% of actual spend. The alert can arrive late and does not stop spending. [AWS Budgets](https://docs.aws.amazon.com/cost-management/latest/userguide/budgets-managing-costs.html)

A run with these CSV files should cost less than 0.01 USD in `us-east-1`. At the reference rate of 5 USD per TB, the 10 MB minimum billed per query is about 0.00005 USD for the SELECT. Athena does not charge for DDL statements. S3 charges for requests and storage. The estimate assumes that the catalog stays within the first million free Glue objects and requests. [Athena](https://aws.amazon.com/athena/pricing/) · [S3](https://aws.amazon.com/s3/pricing/) · [Glue](https://aws.amazon.com/glue/pricing/)

### Steps

1. Configure AWS CLI v2 with a lab profile that can use S3, Athena and Glue Data Catalog. Use an existing private bucket in the same region as Athena. The `primary` workgroup must accept the results location set by the script. [Workgroup settings](https://docs.aws.amazon.com/athena/latest/ug/workgroups-settings-override.html)
2. Run `bash athena.sh BUCKET REGION` with your values. Save the 19-digit ID shown at the start, even if a step fails.
3. The script uploads both CSV files to `portfolio-sales/ID/data/`, runs the three statements in [01_catalog.sql](sql/01_catalog.sql) separately in the `portfolio_sales_ID` database and waits for each one. It then runs [02_monthly_sales.sql](sql/02_monthly_sales.sql) and shows the results. Compare the four rows with the table below. Athena leaves its files in `portfolio-sales/ID/results/`.

### Cleanup

Replace `BUCKET`, `REGION` and `ID` with the values of your run. Review the commands first, then type the ID to confirm when the script asks for it.

```bash
bash athena.sh --dry-run cleanup BUCKET REGION ID
bash athena.sh cleanup BUCKET REGION ID
```

Cleanup removes the external tables, the database and the objects under the prefix of that run. It keeps the bucket. If the bucket has versioning enabled, S3 can keep earlier versions.

## Result

| Athena run | Value |
|---|---|
| Date and region | 2027-01-01, `us-east-2` |
| Query ID | `d92f4d94-a842-4314-80dd-ac148af8fa22` |
| Engine | Athena engine version 3 |
| Status | `SUCCEEDED` |
| Data scanned | 468 bytes, both complete CSV files |
| Total time | 905 ms |

The AWS resources were deleted after saving this data.

| Month | Channel | Completed orders | Revenue (CLP) | Rank |
|---|---|---:|---:|---:|
| 2026-01 | Online | 2 | 40,000 | 1 |
| 2026-01 | Tienda (store) | 1 | 30,000 | 2 |
| 2026-02 | Online | 2 | 40,000 | 1 |
| 2026-02 | Tienda (store) | 2 | 40,000 | 1 |

Online led in January and tied with the store in February. Marketplace is not in the ranking because all its orders were canceled.

From this folder, `python3 -m unittest -v` runs the analysis query on the same CSV files with SQLite and checks the four rows.

## Dashboard

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://franklin-aws-sales.streamlit.app/?lang=en)

To run it locally:

```bash
pip install -r requirements.txt
streamlit run app.py
```

It filters by month, compares channels and shows the SQL query and the Athena run. It repeats the query with SQLite, without connecting to AWS. It is available in English and Spanish.

![Dashboard](../assets/proyecto5-dashboard.png)

## Project structure

```
aws-sales-analytics/
├── app.py                  Streamlit dashboard
├── athena.sh               runs and cleans up the Athena workflow
├── data/                   synthetic orders and channels
├── sql/                    catalog and monthly sales query
└── test_monthly_sales.py   checks the query with SQLite
```
