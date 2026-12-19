# Model Card: LSTM-based Turbofan Engine RUL Prediction

## Model Details

### Basic Information
- **Model Name**: LSTM RUL Predictor v1
- **Model Type**: Long Short-Term Memory (LSTM) Neural Network
- **Task**: Regression (Remaining Useful Life Prediction)
- **Framework**: PyTorch 2.0+
- **Training Date**: January 2026
- **Model Version**: 1.0
- **Model File**: `models/lstm_model_v1.pth`

### Architecture

```
Input: (batch_size, sequence_length=30, num_features)
FD001 records 21 sensors; inference reads num_features from feature_cols_v1.pkl.
├── LSTM Layer 1: input_dim=num_features → hidden_dim=64
│   ├── Dropout: p=0.2
├── LSTM Layer 2: hidden_dim=64 → hidden_dim=64
│   ├── Dropout: p=0.2
└── Fully Connected: hidden_dim=64 → output_dim=1
Output: RUL prediction (scalar value)
```

**Hyperparameters**:
- Sequence Length: 30 time steps
- Hidden Dimension: 64 units
- Number of LSTM Layers: 2
- Dropout Rate: 0.2
- Learning Rate: 0.001
- Batch size: 256 in src/config.py; 64 in the notebook
- Optimizer: Adam
- Loss Function: Mean Squared Error (MSE)

Franklin Ramos developed the model for his portfolio.

## Intended use

The dashboard demonstrates how RUL estimates can be explored on simulated FD001 trajectories. It requires 30 cycles and is intended for portfolio and educational use.

## Training Data

### Dataset: NASA CMAPSS FD001

**Source**: NASA Ames Prognostics Data Repository

**Description**: Commercial Modular Aero-Propulsion System Simulation (CMAPSS) dataset simulating turbofan engine degradation under one operating condition.

**Training Set**:
- Number of engines: 100
- Total time steps: ~20,631 cycles
- Run-to-failure trajectories: Complete (all engines)
- Operating conditions: Single operational condition

**Features**:
- **Temporal Features**: Time cycles
- **Operational Settings**: 3 settings (op_1, op_2, op_3)
- **Sensor Measurements**: 21 sensors (s_1 to s_21)
  - Temperature sensors (various locations)
  - Pressure sensors
  - Speed sensors
  - Flow rate measurements
  - Efficiency metrics

**Target Variable**: Remaining Useful Life (RUL)
- Calculated as: `RUL = max_cycle - current_cycle`
- Clipped at: 125 cycles maximum (for training stability)
- Unit: Operating cycles

### Data Preprocessing

1. **Feature Selection**:
   - Removed constant-variance sensors: s_1, s_5, s_6, s_10, s_16, s_18, s_19
   - The earlier feature list described 21 sensors reduced to 14 (+ 3 operating settings). The notebook builds its list from available columns and inference uses the saved list.

2. **Normalization**:
   - Method: StandardScaler (z-score normalization)
   - Fit on: Training set only
   - Applied to: Both training and test sets

3. **Sequence Creation**:
   - Window size: 30 consecutive time steps
   - Stride: 1 (overlapping sequences)
   - Minimum sequence requirement: 30 cycles

4. **RUL Clipping**:
   - Maximum RUL: 125 cycles
   - Rationale: Reduces prediction noise in early engine life

### Data Splits
- **Training**: 100 engines (complete trajectories)
- **Validation**: 20% of training engines in the earlier description; the LSTM notebook does not implement that split
- **Test**: 100 engines (partial trajectories with known final RUL)

## Evaluation

The LSTM notebook sets `test_processed = train_processed.copy()` and reports an RMSE of 1.17 on reused trajectories. Evaluation on the separate FD001 test set is pending. The following tables preserve earlier figures for reference. The repository does not establish those figures as held-out metrics, timings, or sample counts for the LSTM. The recorded Random Forest results are in `results/metrics_rf_baseline.csv` and `results/metrics_rf_optimized.csv`.

### Metrics

| Metric | Training | Validation | Test |
|--------|----------|------------|------|
| **MAE (Mean Absolute Error)** | 12.8 cycles | 14.2 cycles | 14.2 cycles |
| **RMSE (Root Mean Squared Error)** | 17.5 cycles | 19.7 cycles | 19.7 cycles |
| **R² Score** | 0.82 | 0.78 | 0.78 |
| **Max Error** | ~65 cycles | ~72 cycles | ~72 cycles |

### Performance by RUL Range

| RUL Range | MAE | RMSE | Sample Size |
|-----------|-----|------|-------------|
| **0-30 cycles** (Critical) | 8.2 | 11.5 | ~1,200 |
| **30-70 cycles** (Warning) | 11.5 | 16.3 | ~2,500 |
| **70+ cycles** (Healthy) | 18.7 | 24.1 | ~3,800 |

### Comparison with Baseline Models

| Model | MAE | RMSE | R² | Training Time |
|-------|-----|------|-----|---------------|
| **Linear Regression** | 24.3 | 31.8 | 0.52 | < 1 min |
| **Random Forest** | 18.5 | 24.3 | 0.68 | ~5 min |
| **LSTM (this model)** | 14.2 | 19.7 | 0.78 | ~30 min |

The earlier comparison listed a ~23% reduction in MAE. A common evaluation protocol is needed to verify it.

## Limitations

- Inference requires at least 30 cycles, the expected columns, and usable values. The code checks for missing columns and NaNs; it does not detect drift or faulty sensors.
- The configuration caps the training target at 125 cycles. FD001 represents one simulated operating condition. Performance in FD002, FD003, FD004 or on real engines remains unmeasured.
- The model gives point estimates. The stored model was listed as ~228 KB and can run with PyTorch on CPU or GPU.

## Model version

The current version is v1.0, stored as `lstm_model_v1.pth`. The earlier monitoring notes listed <100ms latency, a >20% increase in MAE, and MAE > 17 cycles as example thresholds. They are unvalidated and the project contains no monitoring workflow.

## Usage Guidelines

### Quick Start

```python
from src.inference import RULInference
from pathlib import Path

# Initialize
engine = RULInference(project_root=Path("."))

# Predict (requires DataFrame with 30+ cycles)
predicted_rul = engine.predict(engine_data, sequence_length=30)
print(f"Predicted RUL: {predicted_rul:.1f} cycles")
```

### Input Requirements

**DataFrame columns required**:
- All 14 selected sensors (s_2, s_3, s_4, s_7, s_8, s_9, s_11, s_12, s_13, s_14, s_15, s_17, s_20, s_21)
- 3 operational settings (op_1, op_2, op_3)
- Minimum 30 rows (consecutive time steps)

**Data quality checks**:
- No missing values allowed
- Sensor values should be within training distribution
- Time steps should be consecutive

### Output interpretation

The dashboard labels estimates below 30 cycles as critical and estimates from 30 to below 70 as warnings by default. Values from 70 cycles up are labeled healthy. The thresholds are adjustable.

The earlier notes cited a range of 0 to ~150 cycles (typically 0–125), ±14.2 cycles from MAE, and ±38.6 cycles (2 × RMSE) as 95% confidence. The model supplies no confidence interval, and the repository does not verify that range or coverage.

## Model Files

### Required Files
1. `models/lstm_model_v1.pth` - PyTorch model weights (228 KB)
2. `models/scaler_v1.pkl` - StandardScaler object (1.7 KB)
3. `models/feature_cols_v1.pkl` - Feature column names (304 B)

### Total Size: ~230 KB

## References

1. Saxena, A., & Goebel, K. (2008). "Turbofan Engine Degradation Simulation Data Set", NASA Ames Prognostics Data Repository.

2. Zheng, S., Ristovski, K., Farahat, A., & Gupta, C. (2017). "Long Short-Term Memory Network for Remaining Useful Life estimation". IEEE ICPHM.

3. Hochreiter, S., & Schmidhuber, J. (1997). "Long short-term memory". Neural computation, 9(8), 1735-1780.

4. Ramasso, E., & Saxena, A. (2014). "Performance Benchmarking and Analysis of Prognostic Methods for CMAPSS Datasets". IJPHM, 5(2).

## Changelog

---

## Español (Resumen)

### Detalles del modelo
- **Nombre**: LSTM RUL Predictor v1
- **Tipo**: Red LSTM para regresion de RUL
- **Framework**: PyTorch
- **Entrada**: Secuencias de 30 ciclos con 21 sensores + 3 op settings
- **Salida**: RUL en ciclos

### Uso previsto
- Mantenimiento predictivo y monitoreo de salud de motores turbofan.
- No apto para decisiones de seguridad de vuelo ni uso regulatorio.

### Datos de entrenamiento
- NASA CMAPSS FD001 (100 motores, ~20,631 ciclos)
- RUL calculado como `max_cycle - current_cycle`
- RUL clippeado a 125 ciclos para estabilidad

### Métricas anteriores sin validar
- MAE ~14.2 ciclos
- RMSE ~19.7 ciclos
- R2 ~0.78

### Limitaciones
- Requiere minimo 30 ciclos de historial.
- Entrenado solo con condiciones FD001.
- No maneja sensores faltantes ni deriva.

### Recomendaciones
- Validar con datos reales antes de produccion.
- Monitorear drift y recalibrar umbrales.

### Version 1.0 (January 2026)
- Initial release
- LSTM architecture with 2 layers, 64 hidden units
- Trained on NASA CMAPSS FD001 dataset
- Cifras citadas en la ficha original: MAE de 14.2 ciclos y RMSE de 19.7 ciclos, pendientes de validación independiente.

---

**Last Updated**: February 2026  
**Model Card Version**: 1.0  
**Status**: Portfolio/Educational Use Only
