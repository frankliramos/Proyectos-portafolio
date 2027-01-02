# Inicio rápido de FD001

[English version](./QUICKSTART.md)

Clona el repositorio completo con Git. El panel importa `portfolio_ui/` desde la raíz del repositorio.

## Instalación local

Usa Python 3.12. Ejecuta los comandos de tu sistema operativo, instala las dependencias e inicia Streamlit.

```bash
git clone https://github.com/frankliramos/Proyectos-portafolio.git
cd Proyectos-portafolio/turbofan-predictive-maintenance
```

**En macOS/Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

**En Windows:**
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

Desde `turbofan-predictive-maintenance/`, usa Docker Compose para construir e iniciar el panel, consultar los registros y detener el servicio.

```bash
docker compose up --build -d
docker compose logs -f
docker compose down
```

Para ejecutar la imagen directamente, usa la raíz del repositorio como contexto de compilación.

```bash
docker build -f Dockerfile -t turbofan-rul ..
docker run --rm -p 8501:8501 turbofan-rul
```

## Streamlit Community Cloud

Crea una copia del repositorio en tu cuenta e inicia sesión en [Streamlit Community Cloud](https://share.streamlit.io). Crea una aplicación desde tu copia, selecciona `turbofan-predictive-maintenance/app.py` y publícala.

## Comprobar el panel

En local, abre `http://localhost:8501`. Selecciona un motor, compara su RUL estimado con la referencia y revisa los gráficos de sensores y la distribución de la flota.

- Si faltan dependencias, activa el entorno y vuelve a ejecutar `pip install -r requirements.txt`.
- Si falta el modelo, comprueba `models/lstm_model_v1.pth`, `models/scaler_v1.pkl` y `models/feature_cols_v1.pkl`.
- Si faltan los datos de prueba, ejecuta `python prepare_test_data.py`.
- Si el puerto está ocupado, ejecuta `streamlit run app.py --server.port 8502`.

Consulta la [guía de despliegue](./DEPLOYMENT_ES.md), la [ficha del modelo](./MODEL_CARD_ES.md) y la [guía de contribución](../CONTRIBUTING_ES.md).
