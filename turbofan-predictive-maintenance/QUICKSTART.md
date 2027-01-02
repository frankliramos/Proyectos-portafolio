# Quick Start Guide

Run the FD001 dashboard locally, in Docker, or on a hosting service.

## Prerequisites

- Python 3.12+ installed
- Git installed
- 2GB free disk space

## Option 1: Local Installation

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

## Option 2: Docker

### Prerequisites
- Docker installed
- Docker Compose installed (optional but recommended)

### Using Docker Compose

```bash
# Clone and navigate to project
git clone https://github.com/frankliramos/Proyectos-portafolio.git
cd Proyectos-portafolio/turbofan-predictive-maintenance

# Start the dashboard
docker-compose up -d

# View logs
docker-compose logs -f

# Stop the dashboard
docker-compose down
```

### Using Docker Directly

```bash
# Build the image
docker build -t turbofan-rul .

# Run the container
docker run -p 8501:8501 \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/models:/app/models \
  turbofan-rul
```

## Option 3: Cloud Deployment

### Deploy to Streamlit Cloud

1. Fork this repository
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Sign in with GitHub
4. Click "New app"
5. Select your fork and choose `turbofan-predictive-maintenance/app.py`
6. Deploy!

### Heroku

These commands are kept for reference. This repository does not document a verified Heroku deployment.

```bash
# Install Heroku CLI
# https://devcenter.heroku.com/articles/heroku-cli

# Login to Heroku
heroku login

# Create app
heroku create your-app-name

# Deploy
git push heroku main
```

## Check the dashboard

Open `http://localhost:8501`. “Turbofan Engine Health Monitor” shows 4 summary cards, the fleet RUL distribution, sensor plots, and data tables.

## Troubleshooting

### Issue: "Module not found" error

```bash
# Reinstall dependencies
pip install --upgrade -r requirements.txt
```

### Issue: "Model file not found"

Ensure you're in the correct directory:
```bash
cd turbofan-predictive-maintenance
ls models/  # Should show lstm_model_v1.pth, scaler_v1.pkl, etc.
```

### Issue: "Port 8501 already in use"

```bash
# Use a different port
streamlit run app.py --server.port 8502
```

The first load computes the estimates. Use “Recalcular RUL” to clear the cached predictions.

## References

Previous estimates were ~30 seconds on first load, < 5 seconds with cached predictions, ~500MB RAM, and ~300MB disk space. No benchmark accompanies those figures.

- Start the panel with `streamlit run app.py` and explore a motor from the sidebar.
- See [README.md](README.md), [full README](README.md), [MODEL_CARD.md](MODEL_CARD.md), and `notebooks/`.
- See [CONTRIBUTING.md](../CONTRIBUTING.md) or report an issue through [GitHub Issues](https://github.com/frankliramos/Proyectos-portafolio/issues).

## Español

Puedes abrir el panel localmente o en Docker.

### Requisitos
- Python 3.12+
- Git
- 2GB de espacio libre

### Opción 1: Instalación local

1. Clonar repositorio:
```bash
git clone https://github.com/frankliramos/Proyectos-portafolio.git
cd Proyectos-portafolio/turbofan-predictive-maintenance
```

2. Crear entorno virtual:
```bash
python3 -m venv venv
source venv/bin/activate
```

3. Instalar dependencias:
```bash
pip install -r requirements.txt
```

4. Ejecutar dashboard:
```bash
streamlit run app.py
```

### Opción 2: Docker

```bash
docker-compose up -d
docker-compose logs -f
```

### Comprobación
- Titulo: "Turbofan Engine Health Monitor"
- 4 KPI cards visibles
- Gráfico de distribucion RUL
- Gráficos de sensores
- Tabla de datos

### Solución de problemas
- Error de modulos: `pip install --upgrade -r requirements.txt`
- Archivos de modelo faltantes: revisar carpeta `models/`
- Puerto ocupado: `streamlit run app.py --server.port 8502`

### Siguientes pasos
Consulta [README.md](README.md), [MODEL_CARD.md](MODEL_CARD.md) y `notebooks/`.
