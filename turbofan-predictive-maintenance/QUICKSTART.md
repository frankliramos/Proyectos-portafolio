# FD001 quick start

[Versión en español](./QUICKSTART_ES.md)

Clone the full repository with Git. The dashboard imports `portfolio_ui/` from the repository root.

## Local installation

Use Python 3.12. Run the commands for your operating system, then install the dependencies and start Streamlit.

```bash
git clone https://github.com/frankliramos/Proyectos-portafolio.git
cd Proyectos-portafolio/turbofan-predictive-maintenance
```

**On macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**On Windows:**
```cmd
python -m venv venv
venv\Scripts\activate
```

```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```

## Docker

From `turbofan-predictive-maintenance/`, use Docker Compose to build and start the dashboard, inspect logs and stop the service.

```bash
docker compose up --build -d
docker compose logs -f
docker compose down
```

To run the image directly, use the repository root as the build context.

```bash
docker build -f Dockerfile -t turbofan-rul ..
docker run --rm -p 8501:8501 turbofan-rul
```

## Streamlit Community Cloud

Fork the repository and sign in to [Streamlit Community Cloud](https://share.streamlit.io). Create an app from your fork, select `turbofan-predictive-maintenance/app.py` and deploy it.

## Check the dashboard

For a local run, open `http://localhost:8501`. Select an engine, compare its estimated RUL with the reference and inspect the sensor plots and fleet distribution.

- Missing dependencies? Activate the environment and rerun `pip install -r requirements.txt`.
- Missing model? Check `models/lstm_model_v1.pth`, `models/scaler_v1.pkl` and `models/feature_cols_v1.pkl`.
- Missing test data? Run `python prepare_test_data.py`.
- Port in use? Run `streamlit run app.py --server.port 8502`.

See the [deployment guide](./DEPLOYMENT.md), [model card](./MODEL_CARD.md) and [contribution guide](../CONTRIBUTING.md).
