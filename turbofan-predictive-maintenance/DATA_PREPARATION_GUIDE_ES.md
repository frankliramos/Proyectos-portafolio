# Preparación de datos de FD001

[English version](./DATA_PREPARATION_GUIDE.md)

Ejecuta los scripts desde la carpeta del proyecto después de instalar las dependencias de `requirements.txt`. Leen los archivos de NASA CMAPSS en `data/raw/` y guardan archivos Parquet en `data/processed/`.

## Archivos de origen y resultados

| Origen | Script | Resultado |
|---|---|---|
| `train_FD001.txt` | `prepare_train_data.py` | `fd001_prepared.parquet` |
| `test_FD001.txt` y `RUL_FD001.txt` | `prepare_test_data.py` | `fd001_test_prepared.parquet` |

Ejecuta cada script por separado o prepara ambos conjuntos con el siguiente comando. Pulsa Enter para continuar.

```bash
python prepare_all_data.py
```

## Vida útil restante

En entrenamiento, resta el ciclo actual del último ciclo del motor. En prueba, suma al RUL de referencia de `RUL_FD001.txt` los ciclos entre la observación actual y la última.

El RUL de referencia del último ciclo observado, tomado de `data/raw/RUL_FD001.txt`, deja 25 de los 100 motores de prueba por debajo de 30 ciclos, 17 entre 30 y 69 y 58 en 70 o más. Son valores de referencia, no estimaciones del modelo.

Los scripts conservan `unit_id`, `time_cycles` y `RUL`. Cambian los nombres de `s_1` a `s_21` por `sensor_1` a `sensor_21` y de `op_1` a `op_3` por `op_setting_1` a `op_setting_3`.

## Comprobaciones y solución de problemas

El conjunto de entrenamiento tiene 20.631 filas y el de prueba 13.096. Cada conjunto contiene 100 motores. El panel necesita el historial completo de prueba para mostrar la evolución de los sensores y estimar el RUL con los últimos 30 ciclos. Si todos los motores aparecen como críticos, comprueba que la aplicación lee el archivo de prueba. Las trayectorias de entrenamiento terminan en la falla.

Si faltan columnas, vuelve a ejecutar `python prepare_test_data.py` y compara las columnas con `models/feature_cols_v1.pkl`. El predictor requiere lecturas válidas para todas las variables.

## Evaluación

Para evaluar el Random Forest, selecciona la última observación de cada motor después de ordenar los datos de prueba. Conserva el archivo completo para el panel.

```python
test_last_cycles = test_data.sort_values(["unit_id", "time_cycles"]).groupby("unit_id").tail(1)
```

El notebook de la LSTM reutiliza trayectorias de entrenamiento. Consulta el estado de la evaluación en la [ficha del modelo](./MODEL_CARD_ES.md).
