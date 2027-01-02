# Changelog

[Versión en español](./CHANGELOG_ES.md)

This project follows [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.1] - 2026-02-04

### Fixed

- Switched the dashboard from training to test trajectories. Training engines all reach failure, so their final RUL was zero and the dashboard marked every engine as critical.
- Corrected `add_true_rul_to_test()` to count backward from the reference RUL at the last observed cycle.
- Updated the test path in `src/config.py` and the loader in `app.py`.

### Added

- `prepare_test_data.py` writes all test cycles to `data/processed/fd001_test_prepared.parquet`.
- The reference RUL at the last observed cycle, from `data/raw/RUL_FD001.txt`, puts 25 of the 100 test engines below 30 cycles, 17 from 30 to 69 and 58 at 70 or more. These are reference values, not model estimates.

## [1.0.0] - 2026-02-03

### Added

- Project README, model card, contribution guide, license and changelog.
- Central configuration for paths, training parameters, dashboard defaults and logging.
- Batch inference, input validation, error messages and logging in `src/inference.py`.
- Dashboard filters, sensor statistics, threshold controls, CSV downloads and comparisons with reference values.
- Docker image and Compose service with mounted data directories and health checks.
- Dependencies for modeling, visualization, tests and code formatting.

### Changed

- Documented the architecture, dropout and forward pass in `src/models.py` and updated the data loading and feature modules.
- Reused cached results and added progress indicators for batch predictions.

### Fixed

- Replaced silent exception handling with explicit errors, removed duplicate predictions and standardized column names.
- Checked required files, columns and missing values before inference.

## [0.1.0] - 2026-01-28

Initial LSTM predictor, Streamlit dashboard, data loaders, feature engineering and notebooks for exploration and modeling.

## Roadmap recorded at the time

- **1.1.0** — Prediction intervals with Monte Carlo dropout, drift detection, FD002–FD004, streaming, automated tests and CI.
- **1.2.0** — LSTM and Transformer ensemble, sensor anomaly detection, email and Slack alerts, mobile layout and multilingual support.
