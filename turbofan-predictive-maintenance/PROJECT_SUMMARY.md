# Project changes

## English

Franklin Ramos · February 3, 2026 · Proyecto 1

The FD001 dashboard shows the estimated RUL by engine, the distribution across the fleet, and sensor histories. It uses 4 summary cards (previously 3), supports CSV export, and can show 10, 50, or all rows.

The defaults are in `src/config.py`, including 64 hidden units, 30 cycles per window and a critical threshold of 30 cycles. The original summary counted 20+ constants. The Docker files are `Dockerfile` (Python 3.12-slim), `docker-compose.yml`, and `.dockerignore`. The 3 launch options listed were local (`streamlit run app.py`), Docker (`docker-compose up`), and cloud hosting (Streamlit Cloud or Heroku). See `QUICKSTART.md` for commands and verification status.

### Figures from the February 2026 summary

The original summary listed 39,593 characters of documentation (from 0), including `README.md` (10,807), `MODEL_CARD.md` (10,432), `CONTRIBUTING.md` (7,476), `CHANGELOG.md` (6,200; v1.0.0), and `QUICKSTART.md` (4,678). It also listed `LICENSE`, PEP 8 guidance, and 17 changed files (6 documentation, 5 source, 3 configuration, and 3 deployment). These are historical counts.

The earlier estimate of docstring coverage (~30% to 100%, a reported change of +70%) has no measurement recorded here.

### Plans recorded at the time

- v1.1: tests, CI, uncertainty estimates, and drift detection.
- v1.2: FD002, FD003, FD004, model ensembles, streaming, and alerts.
- v2.0: transfer learning, a mobile app, an API, and more languages.

## Español

El panel de FD001 muestra el RUL estimado por motor y por flota, permite comparar sensores y exportar resultados a CSV. La configuración principal está en `src/config.py`. Hay archivos para ejecutar el panel en Docker y una guía de inicio en `QUICKSTART.md`.

La evaluación del notebook LSTM reutiliza datos de entrenamiento. Queda pendiente comprobar su error en el conjunto de prueba independiente.

[Repositorio de Franklin Ramos](https://github.com/frankliramos/Proyectos-portafolio)
