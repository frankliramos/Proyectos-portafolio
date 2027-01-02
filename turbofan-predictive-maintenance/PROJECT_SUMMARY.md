# Turbofan predictive maintenance

[Versión en español](./PROJECT_SUMMARY_ES.md)

Franklin Ramos · February 3, 2026 · Proyecto 1

## Dashboard and configuration

The FD001 dashboard estimates remaining useful life (RUL) for individual engines, shows the fleet distribution, plots sensor histories and exports CSV data. The project uses 30-cycle windows, 64 hidden units and a default critical threshold of 30 cycles. See `src/config.py` for configuration.

The [quick start](./QUICKSTART.md) covers local execution, Docker and Streamlit Community Cloud. The Docker setup uses `Dockerfile`, `docker-compose.yml` and `Dockerfile.dockerignore`.

## Evaluation

The [LSTM](./results/metrics_lstm_test.csv) achieved an MAE of **13.87 cycles**, an RMSE of **18.09 cycles** and an R² of **0.81** on the last observed cycle of each of the 100 FD001 test engines.

The [Random Forest baseline](./results/metrics_rf_baseline.csv) achieved a test MAE of **22.09 cycles**, RMSE of **30.81 cycles** and R² of **0.45**.

## Tests and plans

Continuous integration runs the data preparation and exploratory analysis tests. The February 2026 plan lists the following improvements.

- **v1.1** — Uncertainty estimates and drift detection.
- **v1.2** — FD002, FD003, FD004, model ensembles, streaming and alerts.
- **v2.0** — Transfer learning, a mobile app, an API and additional languages.

[Repository](https://github.com/frankliramos/Proyectos-portafolio)
