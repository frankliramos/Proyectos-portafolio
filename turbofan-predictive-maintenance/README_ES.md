# Mantenimiento Predictivo: Predicción de RUL de Motores Turbofan

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-red.svg)](https://streamlit.io)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org)

[English version](./README.md)

## Qué hace el proyecto

Una red LSTM estima la vida útil remanente (RUL) a partir de ventanas de 30 ciclos de NASA CMAPSS FD001, que registra 21 sensores por ciclo. El panel permite explorar las predicciones y el historial de cada motor simulado.

## Dataset

### NASA CMAPSS FD001 Dataset

FD001 simula la degradación de motores turbofan bajo una sola condición operativa.

- **Conjunto de Entrenamiento**: 100 motores con trayectorias completas hasta falla
- **Conjunto de Prueba**: 100 motores con trayectorias parciales (datos censurados)
- **Mediciones de Sensores**: 21 lecturas de sensores por ciclo de tiempo
- **Configuraciones Operacionales**: 3 configuraciones operacionales por medición

**Características Clave**:
- `unit_id`: Identificador único del motor
- `time_cycles`: Paso de tiempo (número de ciclo)
- `op_1`, `op_2`, `op_3`: Configuraciones operacionales
- `s_1` a `s_21`: 21 mediciones de sensores (temperatura, presión, velocidad, etc.). Al preparar los datos, estas columnas pasan a llamarse `sensor_1` a `sensor_21`.
- `RUL`: Vida Útil Remanente (variable objetivo)

**Fuente de Datos**: [NASA Prognostics Data Repository](https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/)

## Estructura del proyecto

```
turbofan-predictive-maintenance/
├── app.py                          # Aplicación dashboard Streamlit
├── README.md / README_ES.md
├── MODEL_CARD.md / MODEL_CARD_ES.md
├── prepare_all_data.py
├── prepare_train_data.py
├── prepare_test_data.py
├── panel/
├── requirements.txt                # Dependencias de Python
├── data/
│   ├── raw/                        # Archivos de datos originales NASA CMAPSS
│   │   ├── train_FD001.txt
│   │   ├── test_FD001.txt
│   │   └── RUL_FD001.txt
│   └── processed/                  # Datos preprocesados
│       ├── fd001_prepared.parquet
│       └── fd001_test_prepared.parquet
├── models/                         # Modelos entrenados y artefactos
│   ├── lstm_model_v1.pth          # Modelo LSTM PyTorch
│   ├── scaler_v1.pkl              # StandardScaler para normalización
│   └── feature_cols_v1.pkl        # Nombres de columnas de características
├── notebooks/                      # Jupyter notebooks para análisis
│   ├── 01_eda_fd001.ipynb         # Análisis Exploratorio de Datos
│   ├── 02_model_baseline_fd001.ipynb  # Modelos baseline (Random Forest)
│   └── 03_model_lstm_fd001.ipynb  # Entrenamiento del modelo LSTM
├── results/                        # Resultados de evaluación del modelo
│   ├── metrics_lstm_test.csv
│   ├── metrics_rf_baseline.csv
│   └── feature_importance_rf.csv
└── src/                            # Módulos de código fuente
    ├── __init__.py
    ├── config.py                   # Configuración y rutas
    ├── data_loading.py             # Utilidades de carga de datos
    ├── evaluate_test.py            # Evaluación de la LSTM en prueba
    ├── features.py                 # Funciones de ingeniería de características
    ├── models.py                   # Arquitecturas de modelos PyTorch
    └── inference.py                # Motor de inferencia para predicciones
```

## Primeros pasos

### Requisitos previos

- Python 3.12 o superior
- Gestor de paquetes pip o conda

### Instalación

1. **Clonar el repositorio**:
```bash
git clone https://github.com/frankliramos/Proyectos-portafolio.git
cd Proyectos-portafolio/turbofan-predictive-maintenance
```

2. **Crear un entorno virtual** (recomendado):
```bash
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate
```

3. **Instalar dependencias**:
```bash
pip install -r requirements.txt
```

4. Comprueba los archivos de NASA CMAPSS en `data/raw/`. Si falta el Parquet de prueba, ejecuta `python prepare_test_data.py`.

### Ejecutar el Dashboard

Iniciar el dashboard interactivo de Streamlit:

```bash
streamlit run app.py
```

Abre `http://localhost:8501`.

## Panel interactivo

El panel calcula el RUL a partir de las trayectorias de prueba de FD001. Consulta la [guía de inicio rápido](./QUICKSTART_ES.md) y la [guía de despliegue](./DEPLOYMENT_ES.md).

![Panel de mantenimiento predictivo](../assets/proyecto1-dashboard.png)

Selecciona un motor, los sensores y el intervalo de ciclos. El panel compara la estimación con la referencia del último ciclo observado, muestra la distribución de la flota y permite ajustar los umbrales y exportar datos a CSV.

Para publicar el panel en Streamlit Community Cloud, selecciona `frankliramos/Proyectos-portafolio`, la rama `main` y `turbofan-predictive-maintenance/app.py`. La aplicación usa `portfolio_ui/` de la raíz del repositorio.

## Arquitectura del modelo

### Red Neuronal LSTM

```python
Arquitectura:
- Capa de Entrada: 30 pasos temporales; la lista guardada define la entrada (FD001 registra 21 sensores por ciclo)
- Capa LSTM 1: 64 unidades ocultas + dropout (0.2)
- Capa LSTM 2: 64 unidades ocultas + dropout (0.2)
- Capa Densa de Salida: 1 unidad (predicción RUL)
- Función de Pérdida: Error Cuadrático Medio (MSE)
- Optimizador: Adam
```

### Evaluación

La [LSTM](./results/metrics_lstm_test.csv) obtuvo un **MAE de 13,87 ciclos**, un **RMSE de 18,09 ciclos** y un **R² de 0,81** en los 100 motores de prueba de FD001, que se excluyeron del entrenamiento. Para cada motor se comparó la predicción del último ciclo observado con el RUL real sin recortar de `RUL_FD001.txt`.

Para reproducir las métricas, ejecuta `python src/evaluate_test.py` desde el directorio del proyecto con los datos originales y los archivos del modelo en `models/`. El [script](./src/evaluate_test.py) escribe los resultados en `results/metrics_lstm_test.csv`.

El [Random Forest de referencia](./results/metrics_rf_baseline.csv) obtuvo en prueba un MAE de **22,09 ciclos**, un RMSE de **30,81 ciclos** y un R² de **0,45**.

El [notebook 03](./notebooks/03_model_lstm_fd001.ipynb) registra un RMSE de **1,17 ciclos** sobre las trayectorias de entrenamiento.

Consulta la [ficha del modelo](./MODEL_CARD_ES.md).

## Entrenamiento del modelo

Consulta la [guía de preparación de datos](./DATA_PREPARATION_GUIDE_ES.md).

### Preprocesamiento de Datos

1. **Cálculo de RUL**: Para datos de entrenamiento, RUL = max(ciclos) - ciclo_actual
2. **Recorte de RUL**: Limitado a máximo de 125 ciclos (reduce ruido en datos de vida temprana)
3. **Escalado de Características**: Normalización con StandardScaler
4. **Creación de Secuencias**: Ventanas deslizantes de 30 ciclos consecutivos

### Proceso de Entrenamiento

Ejecuta `python prepare_all_data.py` para preparar ambos conjuntos y luego ejecuta los notebooks en orden.

1. **EDA**: `notebooks/01_eda_fd001.ipynb`
   - Análisis de correlación de sensores
   - Visualización de patrones de degradación
   - Selección de características

2. **Modelos Baseline**: `notebooks/02_model_baseline_fd001.ipynb`
   - Regresión Random Forest
   - Análisis de importancia de características
   - Ajuste de hiperparámetros

3. **Entrenamiento LSTM**: `notebooks/03_model_lstm_fd001.ipynb`
   - Preparación de secuencias
   - Definición de arquitectura del modelo
   - Entrenamiento de 30 épocas en el notebook
   - Evaluación del modelo

## Ejemplos de uso

### API de Python

```python
from src.inference import RULInference
import pandas as pd
from pathlib import Path

# Inicializar motor de inferencia
project_root = Path.cwd()
inference_engine = RULInference(project_root)

# Cargar datos para un motor específico
df = pd.read_parquet("data/processed/fd001_test_prepared.parquet")
engine_data = df[df['unit_id'] == 42].sort_values('time_cycles')

# Predecir RUL
predicted_rul = inference_engine.predict(engine_data, sequence_length=30)
print(f"RUL Predicho: {predicted_rul:.1f} ciclos")
```

### Predicciones por Lotes

```python
# Predecir para todos los motores
results = {}
for engine_id in df['unit_id'].unique():
    engine_df = df[df['unit_id'] == engine_id].sort_values('time_cycles')
    results[engine_id] = inference_engine.predict(engine_df)

# Crear DataFrame resumen
predictions_df = pd.DataFrame.from_dict(results, orient='index', columns=['RUL'])
predictions_df.to_csv('fleet_predictions.csv')
```

## Análisis de sensores

En el [notebook 01](./notebooks/01_eda_fd001.ipynb), los sensores con mayor correlación absoluta con el RUL son `sensor_11`, `sensor_4`, `sensor_12`, `sensor_7` y `sensor_15`. El notebook 03 guarda su lista de variables en `models/feature_cols_v1.pkl`.

## Limitaciones

FD001 simula una única condición operativa. Queda por medir el efecto sobre la seguridad, la vida del motor y el mantenimiento no programado.

## Mejoras futuras

### Corto Plazo
- [ ] Agregar intervalos de confianza a predicciones (Monte Carlo Dropout)
- [ ] Implementar versionado de modelos y pruebas A/B
- [ ] Agregar detección de anomalías para fallas de sensores
- [ ] Crear reportes automatizados (PDF/email)

### Largo Plazo
- [ ] Soporte multi-tipo de motor (FD002, FD003, FD004)
- [ ] Modelado de conjunto (LSTM + Transformer)
- [ ] Transfer learning para nuevos tipos de motores
- [ ] Integración de datos de streaming en tiempo real
- [ ] App móvil para técnicos de campo

## Referencias

1. **Dataset**: Saxena, A., & Goebel, K. (2008). "Turbofan Engine Degradation Simulation Data Set", NASA Ames Prognostics Data Repository.

2. **Artículo**: Zheng, S., et al. (2017). "Long Short-Term Memory Network for Remaining Useful Life estimation". IEEE International Conference on Prognostics and Health Management.

3. **CMAPSS**: Ramasso, E., & Saxena, A. (2014). "Performance Benchmarking and Analysis of Prognostic Methods for CMAPSS Datasets". International Journal of Prognostics and Health Management.

## Autor

**Franklin Ramos**
- Portafolio: [GitHub Portfolio](https://github.com/frankliramos/Proyectos-portafolio)

## Licencia

Este proyecto es parte de un portafolio de ciencia de datos. Ver archivo `LICENSE` para detalles.

## Agradecimientos

- NASA Ames Research Center por proporcionar el dataset CMAPSS

---
