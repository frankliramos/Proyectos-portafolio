# Mantenimiento predictivo de turbofanes

[English version](./PROJECT_SUMMARY.md)

Franklin Ramos · 3 de febrero de 2026 · Proyecto 1

## Panel y configuración

El panel de FD001 estima la vida útil restante (RUL) de cada motor, muestra la distribución de la flota, grafica el historial de sensores y exporta datos a CSV. El proyecto usa ventanas de 30 ciclos, 64 unidades ocultas y un umbral crítico predeterminado de 30 ciclos. Consulta la configuración en `src/config.py`.

La [guía de inicio rápido](./QUICKSTART_ES.md) cubre la ejecución local, Docker y Streamlit Community Cloud. La configuración de Docker usa `Dockerfile`, `docker-compose.yml` y `Dockerfile.dockerignore`.

## Evaluación

El [Random Forest de referencia](./results/metrics_rf_baseline.csv) obtuvo en prueba un MAE de **22,09 ciclos**, un RMSE de **30,81 ciclos** y un R² de **0,45**. La evaluación independiente de la LSTM está pendiente. El [notebook 03](./notebooks/03_model_lstm_fd001.ipynb) registra un RMSE de **1,17 ciclos** sobre las trayectorias de entrenamiento.

## Planes registrados en febrero de 2026

- **v1.1** — Pruebas, integración continua, estimaciones de incertidumbre y detección de deriva.
- **v1.2** — FD002, FD003, FD004, combinación de modelos, datos en tiempo real y alertas.
- **v2.0** — Aprendizaje por transferencia, una aplicación móvil, una API y más idiomas.

[Repositorio](https://github.com/frankliramos/Proyectos-portafolio)
