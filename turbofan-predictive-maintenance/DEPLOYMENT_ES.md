# Despliegue del panel de FD001

[English version](./DEPLOYMENT.md)

La aplicación de Streamlit estima la vida útil restante (RUL) de motores de prueba simulados. Usa el repositorio completo porque la aplicación importa la interfaz compartida desde `../portfolio_ui/`.

## Despliegue local

Usa Git y Python 3.12. Desde la carpeta del proyecto, sigue la [guía de inicio rápido](./QUICKSTART_ES.md) para crear y activar un entorno virtual. Luego ejecuta estos comandos.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Abre `http://localhost:8501). Selecciona un motor para consultar sus 21 lecturas de sensores y comparar la estimación con la referencia del último ciclo observado. La vista de flota abarca 100 motores. Ajusta los umbrales de estado crítico y precaución, filtra por estado y descarga los datos en CSV.

## Archivos de datos y del modelo

La [guía de preparación](./DATA_PREPARATION_GUIDE_ES.md) explica cómo generar los archivos Parquet. El entrenamiento usa `data/processed/fd001_prepared.parquet`. El panel lee `data/processed/fd001_test_prepared.parquet` y los siguientes archivos.

- `models/lstm_model_v1.pth` contiene los pesos de la LSTM de dos capas con 64 unidades ocultas.
- `models/scaler_v1.pkl` escala las entradas.
- `models/feature_cols_v1.pkl` define las columnas de cada ventana de 30 ciclos.

Consulta la [ficha del modelo](./MODEL_CARD_ES.md) para conocer la evaluación y las limitaciones.

## Docker

Desde `turbofan-predictive-maintenance/`, ejecuta `docker compose up --build`. Compose usa la raíz del repositorio como contexto de compilación, monta `data/`, `models/` y `results/` y expone el puerto 8501. La imagen usa Python 3.12-slim. Para construirla y ejecutarla sin Compose, usa estos comandos desde la misma carpeta.

```bash
docker build -f Dockerfile -t turbofan-rul ..
docker run --rm -p 8501:8501 turbofan-rul
```

Consulta `http://localhost:8501/_stcore/health` para comprobar el estado del servicio de Streamlit. Abre el panel para verificar la carga del modelo y los datos.

## Alojamiento y solución de problemas

En Streamlit Community Cloud selecciona `turbofan-predictive-maintenance/app.py` y usa el archivo `requirements.txt` del proyecto. Para un despliegue privado, configura autenticación, HTTPS y registros en el servidor.

- Si faltan módulos, comprueba el entorno virtual y vuelve a instalar las dependencias. Verifica que `portfolio_ui/` esté en la raíz del repositorio.
- Si faltan datos de prueba, ejecuta `python prepare_test_data.py`. Si faltan los pesos o los archivos de preprocesamiento, restaura los tres archivos de `models/`.
- Streamlit guarda las predicciones en caché. Usa el control de recálculo para actualizar las estimaciones.
- Informa de problemas persistentes en [GitHub](https://github.com/frankliramos/Proyectos-portafolio/issues).
