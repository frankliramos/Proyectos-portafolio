# Registro de cambios

[English version](./CHANGELOG.md)

El proyecto sigue [Keep a Changelog](https://keepachangelog.com/en/1.0.0/) y el [versionado semántico](https://semver.org/spec/v2.0.0.html).

## [1.0.1] - 2026-02-04

### Correcciones

- El panel pasó de las trayectorias de entrenamiento a las de prueba. Todos los motores de entrenamiento llegan a la falla, por lo que su RUL final era cero y el panel clasificaba a todos como críticos.
- Se corrigió `add_true_rul_to_test()` para contar hacia atrás desde el RUL de referencia del último ciclo observado.
- Se actualizó la ruta de prueba en `src/config.py` y la carga de datos en `app.py`.

### Incorporaciones

- `prepare_test_data.py` guarda todos los ciclos de prueba en `data/processed/fd001_test_prepared.parquet`.
- El RUL de referencia del último ciclo observado, tomado de `data/raw/RUL_FD001.txt`, deja 25 de los 100 motores de prueba por debajo de 30 ciclos, 17 entre 30 y 69 y 58 en 70 o más. Son valores de referencia, no estimaciones del modelo.

## [1.0.0] - 2026-02-03

### Incorporaciones

- README del proyecto, ficha del modelo, guía de contribución, licencia y registro de cambios.
- Configuración central de rutas, parámetros de entrenamiento, valores predeterminados del panel y registros.
- Inferencia por lotes, validación de entradas, mensajes de error y registros en `src/inference.py`.
- Filtros, estadísticas de sensores, controles de umbrales, descargas CSV y comparaciones con valores de referencia en el panel.
- Imagen de Docker y servicio de Compose con directorios de datos montados y comprobaciones de estado.
- Dependencias para modelado, visualización, pruebas y formato de código.

### Cambios

- Se documentaron la arquitectura, el dropout y la propagación hacia delante en `src/models.py` y se actualizaron los módulos de carga y preparación de variables.
- Se reutilizaron los resultados en caché y se agregaron indicadores de progreso para las predicciones por lotes.

### Correcciones

- Se sustituyeron las excepciones silenciadas por errores explícitos, se eliminaron predicciones duplicadas y se unificaron los nombres de columnas.
- Se verificaron los archivos obligatorios, las columnas y los valores faltantes antes de la inferencia.

## [0.1.0] - 2026-01-28

Primera versión del predictor LSTM, panel de Streamlit, carga de datos, preparación de variables y notebooks de exploración y modelado.

## Planes registrados en ese momento

- **1.1.0** — Intervalos de predicción con dropout de Monte Carlo, detección de deriva, FD002–FD004, flujo de datos en tiempo real, pruebas automatizadas e integración continua.
- **1.2.0** — Combinación de LSTM y Transformer, detección de anomalías en sensores, alertas por correo y Slack, diseño para móviles y soporte multilingüe.
