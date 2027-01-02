"""Evalúa el LSTM en el último ciclo observado de cada motor de prueba FD001."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import PROJECT_ROOT, RESULTS_DIR
from src.data_loading import load_fd001_rul, load_fd001_test
from src.inference import RULInference


def main():
    test = load_fd001_test().rename(columns={"unit_id": "id", "time_cycles": "cycle"})
    test.columns = test.columns.str.replace("op_", "op_setting_").str.replace("s_", "sensor_")

    # La fila 1 de RUL_FD001.txt corresponde al motor 1.
    actual = load_fd001_rul()["RUL"]
    actual.index += 1
    engine_ids = sorted(test["id"].unique())
    if engine_ids != actual.index.tolist() or not np.isfinite(actual).all():
        raise ValueError("Las referencias de RUL no coinciden con los motores de prueba.")

    inference = RULInference(PROJECT_ROOT)
    predictions = inference.predict_batch(engine_ids, test)
    predicted = pd.Series(predictions, dtype=float).reindex(actual.index)
    if not np.isfinite(predicted).all():
        raise ValueError("Faltan predicciones válidas para uno o más motores.")

    metrics = pd.DataFrame([{
        "mae": mean_absolute_error(actual, predicted),
        "rmse": np.sqrt(mean_squared_error(actual, predicted)),
        "r2": r2_score(actual, predicted),
        "n_engines": len(actual),
    }])
    metrics.to_csv(RESULTS_DIR / "metrics_lstm_test.csv", index=False)
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
