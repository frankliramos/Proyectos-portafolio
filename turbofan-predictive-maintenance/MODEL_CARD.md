# LSTM for turbofan remaining useful life

[Versión en español](./MODEL_CARD_ES.md)

Franklin Ramos · LSTM RUL Predictor v1 · PyTorch

## Intended use and data

The model estimates remaining useful life (RUL) in cycles for simulated NASA CMAPSS FD001 engines. The dashboard illustrates predictions for educational use. FD001 covers one operating condition. Training uses 20,631 cycles from 100 engines observed until failure. The test set contains 13,096 cycles from 100 other engines with partial histories and a reference RUL at the final observed cycle.

## Architecture and training

The input is a sequence of 30 consecutive cycles. Notebook 03 reports 24 features per cycle, including 21 sensors and 3 operating settings. The two LSTM layers have 64 hidden units each and dropout of 0.2 between layers. A linear layer maps the final hidden state to one estimate.

The notebook fills missing readings forward and backward within each engine, fits a StandardScaler on training data and creates overlapping windows with stride 1. It caps training RUL at 125 cycles and uses the target from the last cycle in each window. Training uses Adam, mean squared error, learning rate 0.001, batch size 64 and 30 epochs.

## Evaluation

The [LSTM](./results/metrics_lstm_test.csv) achieved an **MAE of 13.87 cycles**, an **RMSE of 18.09 cycles** and an **R² of 0.81** on 100 FD001 test engines held out from training. For each engine, the evaluation compared the prediction at the last observed cycle with the uncapped true RUL from `RUL_FD001.txt`.

To reproduce the metrics, run `python src/evaluate_test.py` from the project directory with the raw data and the model files in `models/`. The [script](./src/evaluate_test.py) writes the results to `results/metrics_lstm_test.csv`.

The [Random Forest baseline](./results/metrics_rf_baseline.csv) achieved a test MAE of **22.09 cycles**, RMSE of **30.81 cycles** and R² of **0.45**.

[Notebook 03](./notebooks/03_model_lstm_fd001.ipynb) reports an RMSE of **1.17 cycles** on training trajectories.

Notebook 03 assigns `test_processed = train_processed.copy()` and scores the last window of each training engine, where the reference RUL is zero. The Random Forest notebook evaluates the last observed cycle of each test engine.

## Inference

Run this example from the project directory after [preparing the data](./DATA_PREPARATION_GUIDE.md).

```python
from pathlib import Path
import pandas as pd
from src.inference import RULInference

data = pd.read_parquet("data/processed/fd001_test_prepared.parquet")
engine = data[data["unit_id"] == 1].sort_values("time_cycles")
print(RULInference(Path.cwd()).predict(engine))
```

The predictor reads `models/lstm_model_v1.pth`, `models/scaler_v1.pkl` and `models/feature_cols_v1.pkl`. Supply at least 30 cycles in chronological order with all saved columns and valid readings. Inference uses the last 30 cycles and clips negative estimates to zero.

## Interpretation and limitations

The dashboard defaults to critical below 30 cycles, warning from 30 to below 70 and healthy from 70 onward. Adjusting these thresholds changes the status labels. The model produces a point estimate without a confidence interval. Performance on other operating conditions and real engines remains untested.

## References

1. Saxena, A., & Goebel, K. (2008). "Turbofan Engine Degradation Simulation Data Set", NASA Ames Prognostics Data Repository.

2. Zheng, S., Ristovski, K., Farahat, A., & Gupta, C. (2017). "Long Short-Term Memory Network for Remaining Useful Life estimation". IEEE ICPHM.

3. Hochreiter, S., & Schmidhuber, J. (1997). "Long short-term memory". Neural computation, 9(8), 1735-1780.

4. Ramasso, E., & Saxena, A. (2014). "Performance Benchmarking and Analysis of Prognostic Methods for CMAPSS Datasets". IJPHM, 5(2).
