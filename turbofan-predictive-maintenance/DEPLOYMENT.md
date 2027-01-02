# Deploying the FD001 dashboard

[Versión en español](./DEPLOYMENT_ES.md)

The Streamlit app estimates remaining useful life (RUL) for simulated test engines. Use the full repository because the app imports the shared interface from `../portfolio_ui/`.

## Local deployment

Use Git and Python 3.12. From the project directory, follow the [quick start](./QUICKSTART.md) to create and activate a virtual environment. Then run these commands.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Open `http://localhost:8501`. Select an engine to inspect its 21 sensor readings and compare the estimate with the reference at the last observed cycle. The fleet view covers 100 engines. Adjust the critical and warning thresholds, filter by status and download CSV data.

## Data and model files

The [preparation guide](./DATA_PREPARATION_GUIDE.md) explains how to generate the Parquet files. Training uses `data/processed/fd001_prepared.parquet`. The dashboard reads `data/processed/fd001_test_prepared.parquet` and the following artifacts.

- `models/lstm_model_v1.pth` contains the weights for the two-layer LSTM with 64 hidden units.
- `models/scaler_v1.pkl` scales the inputs.
- `models/feature_cols_v1.pkl` defines the columns for each 30-cycle window.

See the [model card](./MODEL_CARD.md) for the evaluation and limitations.

## Docker

From `turbofan-predictive-maintenance/`, run `docker compose up --build`. Compose uses the repository root as the build context, mounts `data/`, `models/` and `results/`, and exposes port 8501. The image uses Python 3.12-slim. To build and run it without Compose, use these commands from the same folder.

```bash
docker build -f Dockerfile -t turbofan-rul ..
docker run --rm -p 8501:8501 turbofan-rul
```

Check `http://localhost:8501/_stcore/health` for the Streamlit service status. Open the dashboard to verify that the model and data load.

## Hosting and troubleshooting

On Streamlit Community Cloud select `turbofan-predictive-maintenance/app.py` and use the project's `requirements.txt`. For a private deployment, configure authentication, HTTPS and logging on the host.

- For missing modules, check the virtual environment and install the dependencies again. Check that `portfolio_ui/` is present at the repository root.
- For missing test data, run `python prepare_test_data.py`. For missing weights or preprocessing files, restore the three artifacts from `models/`.
- Streamlit caches predictions. Use the recompute control to refresh estimates.
- Report persistent issues on [GitHub](https://github.com/frankliramos/Proyectos-portafolio/issues).
