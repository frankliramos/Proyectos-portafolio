# LSTM para estimar la vida útil restante de turbofanes

[English version](./MODEL_CARD.md)

Franklin Ramos · LSTM RUL Predictor v1 · PyTorch

## Uso previsto y datos

El modelo estima la vida útil restante (RUL) en ciclos de motores simulados de NASA CMAPSS FD001. El panel ilustra las predicciones con fines educativos. FD001 abarca una sola condición operativa. El entrenamiento usa 20.631 ciclos de 100 motores observados hasta la falla. El conjunto de prueba contiene 13.096 ciclos de otros 100 motores con historiales parciales y un RUL de referencia en el último ciclo observado.

## Arquitectura y entrenamiento

La entrada es una secuencia de 30 ciclos consecutivos. El notebook 03 registra 24 variables por ciclo, incluidos 21 sensores y 3 ajustes operativos. Las dos capas LSTM tienen 64 unidades ocultas cada una y dropout de 0,2 entre capas. Una capa lineal convierte el último estado oculto en una estimación.

El notebook rellena las lecturas faltantes hacia delante y hacia atrás por motor, ajusta un StandardScaler con los datos de entrenamiento y crea ventanas solapadas con un paso de 1 ciclo. Limita el RUL de entrenamiento a 125 ciclos y usa como objetivo el último ciclo de cada ventana. El entrenamiento usa Adam, error cuadrático medio, tasa de aprendizaje de 0,001, lotes de 64 y 30 épocas.

## Evaluación

La [LSTM](./results/metrics_lstm_test.csv) obtuvo un **MAE de 13,87 ciclos**, un **RMSE de 18,09 ciclos** y un **R² de 0,81** en los 100 motores de prueba de FD001, que se excluyeron del entrenamiento. Para cada motor se comparó la predicción del último ciclo observado con el RUL real sin recortar de `RUL_FD001.txt`.

Para reproducir las métricas, ejecuta `python src/evaluate_test.py` desde el directorio del proyecto con los datos originales y los archivos del modelo en `models/`. El [script](./src/evaluate_test.py) escribe los resultados en `results/metrics_lstm_test.csv`.

El [Random Forest de referencia](./results/metrics_rf_baseline.csv) obtuvo en prueba un MAE de **22,09 ciclos**, un RMSE de **30,81 ciclos** y un R² de **0,45**.

El [notebook 03](./notebooks/03_model_lstm_fd001.ipynb) registra un RMSE de **1,17 ciclos** sobre las trayectorias de entrenamiento.

El notebook 03 asigna `test_processed = train_processed.copy()` y evalúa la última ventana de cada motor de entrenamiento, donde el RUL de referencia es cero. El notebook de Random Forest evalúa el último ciclo observado de cada motor de prueba.

## Inferencia

Ejecuta este ejemplo desde la carpeta del proyecto después de [preparar los datos](./DATA_PREPARATION_GUIDE_ES.md).

```python
from pathlib import Path
import pandas as pd
from src.inference import RULInference

data = pd.read_parquet("data/processed/fd001_test_prepared.parquet")
engine = data[data["unit_id"] == 1].sort_values("time_cycles")
print(RULInference(Path.cwd()).predict(engine))
```

El predictor lee `models/lstm_model_v1.pth`, `models/scaler_v1.pkl` y `models/feature_cols_v1.pkl`. Proporciona al menos 30 ciclos en orden cronológico con todas las columnas guardadas y lecturas válidas. La inferencia usa los últimos 30 ciclos y lleva a cero las estimaciones negativas.

## Interpretación y limitaciones

El panel clasifica por defecto como crítico un RUL inferior a 30 ciclos, como precaución de 30 a menos de 70 y como saludable a partir de 70. Ajustar los umbrales cambia las etiquetas de estado. El modelo ofrece una estimación puntual sin intervalo de confianza. Queda por evaluar el rendimiento en otras condiciones de operación y en motores reales.

## Referencias

1. Saxena, A., & Goebel, K. (2008). "Turbofan Engine Degradation Simulation Data Set", NASA Ames Prognostics Data Repository.

2. Zheng, S., Ristovski, K., Farahat, A., & Gupta, C. (2017). "Long Short-Term Memory Network for Remaining Useful Life estimation". IEEE ICPHM.

3. Hochreiter, S., & Schmidhuber, J. (1997). "Long short-term memory". Neural computation, 9(8), 1735-1780.

4. Ramasso, E., & Saxena, A. (2014). "Performance Benchmarking and Analysis of Prognostic Methods for CMAPSS Datasets". IJPHM, 5(2).
