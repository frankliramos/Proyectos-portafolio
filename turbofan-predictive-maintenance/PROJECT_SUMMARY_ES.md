# Mantenimiento predictivo de turbofanes

[English version](./PROJECT_SUMMARY.md)

Franklin Ramos · 3 de febrero de 2026 · Proyecto 1

## Panel y configuración

El panel de FD001 estima la vida útil restante (RUL) de cada motor, muestra la distribución de la flota, grafica el historial de sensores y exporta datos a CSV. El proyecto usa ventanas de 30 ciclos, 64 unidades ocultas y un umbral crítico predeterminado de 30 ciclos. Consulta la configuración en `src/config.py`.

La [guía de inicio rápido](./QUICKSTART_ES.md) cubre la ejecución local, Docker y Streamlit Community Cloud. La configuración de Docker usa `Dockerfile`, `docker-compose.yml` y `Dockerfile.dockerignore`.

## Evaluación

La [LSTM](./results/metrics_lstm_test.csv) obtuvo un MAE de **13,87 ciclos**, un RMSE de **18,09 ciclos** y un R² de **0,81** en el último ciclo observado de cada uno de los 100 motores de prueba de FD001.

El [Random Forest de referencia](./results/metrics_rf_baseline.csv) obtuvo en prueba un MAE de **22,09 ciclos**, un RMSE de **30,81 ciclos** y un R² de **0,45**.

## Pruebas y planes

La integración continua ejecuta las pruebas de preparación de datos y análisis exploratorio. El plan de febrero de 2026 incluye las siguientes mejoras.

- **v1.1** — Estimaciones de incertidumbre y detección de deriva.
- **v1.2** — FD002, FD003, FD004, combinación de modelos, datos en tiempo real y alertas.
- **v2.0** — Aprendizaje por transferencia, una aplicación móvil, una API y más idiomas.

[Repositorio](https://github.com/frankliramos/Proyectos-portafolio)
