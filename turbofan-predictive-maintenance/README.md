# Predictive Maintenance: Turbofan Engine RUL Prediction

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.0+-red.svg)](https://streamlit.io)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-orange.svg)](https://pytorch.org)

[Versión en español](./README_ES.md)

## What the project does

An LSTM estimates remaining useful life (RUL) from 30-cycle windows of NASA CMAPSS FD001, which records 21 sensors per cycle. The dashboard shows estimates alongside each simulated engine's sensor history.

## Dataset

### NASA CMAPSS FD001 Dataset

FD001 simulates turbofan degradation under one operating condition.

- **Training Set**: 100 engines with complete run-to-failure trajectories
- **Test Set**: 100 engines with partial trajectories (censored data)
- **Sensor Measurements**: 21 sensor readings per time cycle
- **Operational Settings**: 3 operational settings per measurement

**Key Features**:
- `unit_id`: Unique engine identifier
- `time_cycles`: Time step (cycle number)
- `op_1`, `op_2`, `op_3`: Operational settings
- `s_1` to `s_21`: 21 sensor measurements (temperature, pressure, speed, etc.). Data preparation renames these columns to `sensor_1` through `sensor_21`.
- `RUL`: Remaining Useful Life (target variable)

**Data Source**: [NASA Prognostics Data Repository](https://ti.arc.nasa.gov/tech/dash/groups/pcoe/prognostic-data-repository/)

## Project Structure

```
turbofan-predictive-maintenance/
├── app.py                          # Streamlit dashboard application
├── README.md / README_ES.md
├── MODEL_CARD.md / MODEL_CARD_ES.md
├── prepare_all_data.py
├── prepare_train_data.py
├── prepare_test_data.py
├── panel/
├── requirements.txt                # Python dependencies
├── data/
│   ├── raw/                        # Original NASA CMAPSS data files
│   │   ├── train_FD001.txt
│   │   ├── test_FD001.txt
│   │   └── RUL_FD001.txt
│   └── processed/                  # Preprocessed data
│       ├── fd001_prepared.parquet
│       └── fd001_test_prepared.parquet
├── models/                         # Trained models and artifacts
│   ├── lstm_model_v1.pth          # PyTorch LSTM model
│   ├── scaler_v1.pkl              # StandardScaler for feature normalization
│   └── feature_cols_v1.pkl        # Feature column names
├── notebooks/                      # Jupyter notebooks for analysis
│   ├── 01_eda_fd001.ipynb         # Exploratory Data Analysis
│   ├── 02_model_baseline_fd001.ipynb  # Baseline models (Random Forest)
│   └── 03_model_lstm_fd001.ipynb  # LSTM model training
├── results/                        # Model evaluation results
│   ├── metrics_lstm_test.csv
│   ├── metrics_rf_baseline.csv
│   └── feature_importance_rf.csv
└── src/                            # Source code modules
    ├── __init__.py
    ├── config.py                   # Configuration and paths
    ├── data_loading.py             # Data loading utilities
    ├── evaluate_test.py            # LSTM test evaluation
    ├── features.py                 # Feature engineering functions
    ├── models.py                   # PyTorch model architectures
    └── inference.py                # Inference engine for predictions
```

## Getting Started

### Prerequisites

- Python 3.12 or higher
- pip or conda package manager

### Installation

1. **Clone the repository**:
```bash
git clone https://github.com/frankliramos/Proyectos-portafolio.git
cd Proyectos-portafolio/turbofan-predictive-maintenance
```

2. **Create a virtual environment** (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**:
```bash
pip install -r requirements.txt
```

4. Check `data/raw/` for the NASA CMAPSS files. If the test Parquet file is missing, run `python prepare_test_data.py`.

### Running the Dashboard

Launch the interactive Streamlit dashboard:

```bash
streamlit run app.py
```

Open `http://localhost:8501`.

## Interactive dashboard

The dashboard estimates RUL from the FD001 test trajectories. See the [quick start](./QUICKSTART.md) and [deployment guide](./DEPLOYMENT.md).

![Predictive maintenance dashboard](../assets/proyecto1-dashboard.png)

Select an engine, sensors and a cycle range. The dashboard compares the estimate with the reference at the last observed cycle, shows the fleet distribution and lets you adjust thresholds and export data to CSV.

To publish on Streamlit Community Cloud, select `frankliramos/Proyectos-portafolio`, branch `main` and `turbofan-predictive-maintenance/app.py`. The app uses `portfolio_ui/` from the repository root.

## Model Architecture

### LSTM Neural Network

```python
Architecture:
- Input Layer: 30 timesteps; input width comes from the saved feature list (FD001 records 21 sensors per cycle)
- LSTM Layer 1: 64 hidden units + dropout (0.2)
- LSTM Layer 2: 64 hidden units + dropout (0.2)
- Dense Output Layer: 1 unit (RUL prediction)
- Loss Function: Mean Squared Error (MSE)
- Optimizer: Adam
```

### Evaluation

The [LSTM](./results/metrics_lstm_test.csv) achieved an **MAE of 13.87 cycles**, an **RMSE of 18.09 cycles** and an **R² of 0.81** on 100 FD001 test engines held out from training. For each engine, the evaluation compared the prediction at the last observed cycle with the uncapped true RUL from `RUL_FD001.txt`.

To reproduce the metrics, run `python src/evaluate_test.py` from the project directory with the raw data and the model files in `models/`. The [script](./src/evaluate_test.py) writes the results to `results/metrics_lstm_test.csv`.

The [Random Forest baseline](./results/metrics_rf_baseline.csv) achieved a test MAE of **22.09 cycles**, RMSE of **30.81 cycles** and R² of **0.45**.

[Notebook 03](./notebooks/03_model_lstm_fd001.ipynb) reports an RMSE of **1.17 cycles** on training trajectories.

See the [model card](./MODEL_CARD.md).

## Model Training

See the [data preparation guide](./DATA_PREPARATION_GUIDE.md).

### Data Preprocessing

1. **RUL Calculation**: For training data, RUL = max(cycles) - current_cycle
2. **RUL Clipping**: Limited to maximum of 125 cycles (reduces noise in early-life data)
3. **Feature Scaling**: StandardScaler normalization
4. **Sequence Creation**: Sliding windows of 30 consecutive cycles

### Training Process

Run `python prepare_all_data.py` to prepare both datasets, then run the notebooks in order.

1. **EDA**: `notebooks/01_eda_fd001.ipynb`
   - Sensor correlation analysis
   - Degradation pattern visualization
   - Feature selection

2. **Baseline Models**: `notebooks/02_model_baseline_fd001.ipynb`
   - Random Forest regression
   - Feature importance analysis
   - Hyperparameter tuning

3. **LSTM Training**: `notebooks/03_model_lstm_fd001.ipynb`
   - Sequence preparation
   - Model architecture definition
   - Training for 30 epochs in the notebook
   - Model evaluation

## Usage Examples

### Python API

```python
from src.inference import RULInference
import pandas as pd
from pathlib import Path

# Initialize inference engine
project_root = Path.cwd()
inference_engine = RULInference(project_root)

# Load data for a specific engine
df = pd.read_parquet("data/processed/fd001_test_prepared.parquet")
engine_data = df[df['unit_id'] == 42].sort_values('time_cycles')

# Predict RUL
predicted_rul = inference_engine.predict(engine_data, sequence_length=30)
print(f"Predicted RUL: {predicted_rul:.1f} cycles")
```

### Batch Predictions

```python
# Predict for all engines
results = {}
for engine_id in df['unit_id'].unique():
    engine_df = df[df['unit_id'] == engine_id].sort_values('time_cycles')
    results[engine_id] = inference_engine.predict(engine_df)

# Create summary DataFrame
predictions_df = pd.DataFrame.from_dict(results, orient='index', columns=['RUL'])
predictions_df.to_csv('fleet_predictions.csv')
```

## Sensor analysis

In [notebook 01](./notebooks/01_eda_fd001.ipynb), the sensors with the highest absolute correlation with RUL are `sensor_11`, `sensor_4`, `sensor_12`, `sensor_7` and `sensor_15`. Notebook 03 saves its feature list in `models/feature_cols_v1.pkl`.

## Limitations

FD001 simulates a single operating condition. Effects on safety, engine life and unscheduled maintenance remain unmeasured.

## Future Improvements

### Short-Term
- [ ] Add confidence intervals to predictions (Monte Carlo Dropout)
- [ ] Implement model versioning and A/B testing
- [ ] Add anomaly detection for sensor failures
- [ ] Create automated reporting (PDF/email)

### Long-Term
- [ ] Multi-engine type support (FD002, FD003, FD004)
- [ ] Ensemble modeling (LSTM + Transformer)
- [ ] Transfer learning for new engine types
- [ ] Real-time streaming data integration
- [ ] Mobile app for field technicians

## References

1. **Dataset**: Saxena, A., & Goebel, K. (2008). "Turbofan Engine Degradation Simulation Data Set", NASA Ames Prognostics Data Repository.

2. **Paper**: Zheng, S., et al. (2017). "Long Short-Term Memory Network for Remaining Useful Life estimation". IEEE International Conference on Prognostics and Health Management.

3. **CMAPSS**: Ramasso, E., & Saxena, A. (2014). "Performance Benchmarking and Analysis of Prognostic Methods for CMAPSS Datasets". International Journal of Prognostics and Health Management.

## Author

**Franklin Ramos**
- Portfolio: [GitHub Portfolio](https://github.com/frankliramos/Proyectos-portafolio)

## License

This project is part of a data science portfolio. See `LICENSE` file for details.

## Acknowledgments

- NASA Ames Research Center for providing the CMAPSS dataset

---
