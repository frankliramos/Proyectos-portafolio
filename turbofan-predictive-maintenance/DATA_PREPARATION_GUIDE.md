# Preparing FD001 data

[Versión en español](./DATA_PREPARATION_GUIDE_ES.md)

Run the scripts from the project directory after installing `requirements.txt`. They read NASA CMAPSS files in `data/raw/` and write Parquet files to `data/processed/`.

## Source files and outputs

| Source | Script | Output |
|---|---|---|
| `train_FD001.txt` | `prepare_train_data.py` | `fd001_prepared.parquet` |
| `test_FD001.txt` and `RUL_FD001.txt` | `prepare_test_data.py` | `fd001_test_prepared.parquet` |

Run either script separately or prepare both sets with the following command. Press Enter to continue.

```bash
python prepare_all_data.py
```

## Remaining useful life

For training, subtract the current cycle from the engine's final cycle. For testing, add the cycles between the current and final observations to the reference RUL from `RUL_FD001.txt`.

The reference RUL at the last observed cycle, from `data/raw/RUL_FD001.txt`, puts 25 of the 100 test engines below 30 cycles, 17 from 30 to 69 and 58 at 70 or more. These are reference values, not model estimates.

The scripts keep `unit_id`, `time_cycles` and `RUL`. They rename `s_1` through `s_21` to `sensor_1` through `sensor_21` and `op_1` through `op_3` to `op_setting_1` through `op_setting_3`.

## Checks and troubleshooting

Training has 20,631 rows and testing has 13,096. Each set has 100 engines. The dashboard needs the complete test history to show sensor trends and estimate RUL from the last 30 cycles. If all engines appear critical, check that the app reads the test file. The training trajectories end at failure.

If columns are missing, rerun `python prepare_test_data.py` and compare the columns with `models/feature_cols_v1.pkl`. The predictor requires valid readings for every feature.

## Evaluation

For the Random Forest evaluation, select the last observation per engine after sorting the test data. Keep the full file for the dashboard.

```python
test_last_cycles = test_data.sort_values(["unit_id", "time_cycles"]).groupby("unit_id").tail(1)
```

The LSTM notebook reuses training trajectories. See the [model card](./MODEL_CARD.md) for the evaluation status.
