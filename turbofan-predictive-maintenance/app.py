# app.py
"""Streamlit dashboard for NASA CMAPSS FD001."""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import logging
import sys
from pathlib import Path
from typing import Dict, Any, Optional
from datetime import datetime


def _find_project_root(start_path: Path) -> Path:
    """Find the parent directory with project assets."""
    current = start_path.resolve()
    for candidate in [current, *current.parents]:
        if (candidate / "src").exists() and (candidate / "models").exists():
            return candidate
    raise FileNotFoundError(
        "No se pudo determinar la raíz del proyecto (faltan carpetas 'src' y 'models')."
    )


PROJECT_ROOT = _find_project_root(Path(__file__).parent)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference import RULInference

# Logging configuration
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Page config and styling
st.set_page_config(
    page_title="Predictive Maintenance Dashboard",
    layout="wide",
    page_icon="✈️",
    initial_sidebar_state="expanded",
)
sns.set_style("darkgrid")

# Load inference engine


@st.cache_resource
def load_inference_engine() -> Optional[RULInference]:
    """Load the saved LSTM artifacts once."""
    try:
        logger.info("Cargando motor de inferencia...")
        engine = RULInference(PROJECT_ROOT)
        logger.info("Motor de inferencia cargado exitosamente")
        return engine
    except FileNotFoundError as e:
        logger.error(f"Archivos del modelo no encontrados: {e}")
        st.error(f"Faltan archivos del modelo. {e}")
        st.stop()
    except Exception as e:
        logger.error(f"Error al cargar motor de inferencia: {e}")
        st.error(f"Error inesperado al cargar el modelo: {e}")
        st.stop()


infer_engine = load_inference_engine()


# Load and prepare data
@st.cache_data
def load_data() -> Optional[pd.DataFrame]:
    """Read the prepared FD001 test data."""
    try:
        data_path = PROJECT_ROOT / "data" / "processed" / "fd001_test_prepared.parquet"
        if not data_path.exists():
            logger.error(f"Archivo de datos no encontrado: {data_path}")
            st.error(f"No se encontró el archivo {data_path}")
            return None

        logger.info(f"Cargando datos desde {data_path}")
        df = pd.read_parquet(data_path)

        # Normalize names if needed
        if "unit_id" in df.columns:
            df = df.rename(columns={"unit_id": "id"})
        if "time_cycles" in df.columns:
            df = df.rename(columns={"time_cycles": "cycle"})

        # Align columns to avoid scaler/model errors
        df = df.reset_index(drop=True)

        logger.info(f"Datos cargados: {df.shape[0]} filas, {df.shape[1]} columnas")
        return df

    except Exception as e:
        logger.error(f"Error al cargar datos: {e}")
        st.error(f"Error al cargar datos: {e}")
        return None


df = load_data()

if df is None:
    st.stop()

# Minimal validation
if "id" not in df.columns or "cycle" not in df.columns:
    logger.error("DataFrame no contiene columnas requeridas 'id' y 'cycle'")
    st.error(
        "El DataFrame cargado no contiene las columnas 'id' y 'cycle'. Revisa el archivo procesado."
    )
    st.stop()

engine_ids = np.sort(df["id"].unique())
logger.info(f"Dataset listo: {len(engine_ids)} motores únicos")

# Sidebar controls
st.sidebar.header("Configuración")

# Model information
with st.sidebar.expander("Modelo", expanded=False):
    st.markdown(
        """
    LSTM v1.0 · NASA CMAPSS FD001  
    2 capas, 64 unidades ocultas. Actualización en febrero de 2026.
    """
    )

st.sidebar.markdown("---")
st.sidebar.subheader("Motor")
selected_id = st.sidebar.selectbox(
    "ID del motor", engine_ids, help="Elige un motor"
)

# Thresholds for health state classification (customizable)
st.sidebar.markdown("---")
st.sidebar.subheader("Umbrales de RUL")
critical_thr = st.sidebar.slider(
    "Crítico (RUL <)",
    min_value=0,
    max_value=200,
    value=30,
    step=5,
    help="Motores con RUL menor a este valor se marcan como críticos",
)
warning_thr = st.sidebar.slider(
    "Precaución (RUL <)",
    min_value=0,
    max_value=300,
    value=70,
    step=5,
    help="Motores con RUL menor a este valor se marcan con precaución",
)

# Cycle visualization
st.sidebar.markdown("---")
st.sidebar.subheader("Rango de ciclos")
show_full_cycles = st.sidebar.checkbox("Mostrar todos los ciclos", value=True)
min_cycle, max_cycle = int(df["cycle"].min()), int(df["cycle"].max())
if show_full_cycles:
    cycle_range = (min_cycle, max_cycle)
else:
    # Allow user to pick a subrange
    cycle_range = st.sidebar.select_slider(
        "Rango de ciclos",
        options=list(range(min_cycle, max_cycle + 1)),
        value=(max(min_cycle, max_cycle - 100), max_cycle),
    )

# Default sensors in multiselect
available_sensors = [c for c in df.columns if c.startswith("sensor")]
default_sensors = [
    s for s in ["sensor_4", "sensor_11", "sensor_12"] if s in available_sensors
]

# Recompute all predictions (cached)
st.sidebar.markdown("---")
recompute_all = st.sidebar.button(
    "Recalcular RUL", help="Recalcular predicciones para todos los motores"
)


# Helper: compute predictions for all engines (cached)
@st.cache_data
def compute_all_predictions(ids: np.ndarray) -> Dict[int, Optional[float]]:
    """Cache one RUL estimate per engine."""
    results = {}
    progress_bar = st.progress(0)
    status_text = st.empty()

    for idx, mid in enumerate(ids):
        try:
            status_text.text(f"Procesando motor {mid} ({idx+1}/{len(ids)})...")
            engine_df = df[df["id"] == mid].sort_values("cycle")
            pred = infer_engine.predict(engine_df)
            results[int(mid)] = float(pred) if pred is not None else np.nan
        except Exception as e:
            logger.error(f"Error prediciendo motor {mid}: {e}")
            results[int(mid)] = np.nan

        progress_bar.progress((idx + 1) / len(ids))

    progress_bar.empty()
    status_text.empty()
    logger.info(
        f"Predicciones completadas: {sum(~np.isnan(list(results.values())))} exitosas de {len(ids)}"
    )
    return results


# If user asks to recompute, clear cache then recompute
if recompute_all:
    compute_all_predictions.clear()
    logger.info("Cache de predicciones limpiado")

with st.spinner("Calculando RUL predicho para todos los motores..."):
    all_preds = compute_all_predictions(engine_ids)

# Selected engine data
engine_data = df[df["id"] == selected_id].sort_values("cycle").reset_index(drop=True)

# Validate that data exists
if engine_data.empty:
    st.error(f"No se encontraron datos para el motor {selected_id}")
    st.stop()

# Apply selected cycle range
engine_data_filtered = engine_data[
    (engine_data["cycle"] >= cycle_range[0]) & (engine_data["cycle"] <= cycle_range[1])
]

if engine_data_filtered.empty:
    st.warning(
        f"No hay datos para el motor {selected_id} en el rango de ciclos seleccionado."
    )
    st.stop()

current_cycle = int(engine_data["cycle"].max())
logger.info(
    f"Motor seleccionado: {selected_id}, ciclos totales: {len(engine_data)}, ciclo actual: {current_cycle}"
)

# Prediction for selected engine (use full engine data, not filtered)
try:
    prediction = all_preds.get(selected_id, np.nan)
    prediction_val = float(prediction) if prediction is not None else np.nan
except Exception as e:
    logger.error(f"Error obteniendo predicción para motor {selected_id}: {e}")
    prediction_val = np.nan

# Get real RUL if present (last cycle)
real_rul = None
if "RUL" in engine_data.columns:
    # If RUL exists in processed data, use the last value (may be clipped)
    real_rul = float(engine_data["RUL"].values[-1])
    logger.debug(f"RUL real disponible para motor {selected_id}: {real_rul:.1f}")


# Helper: health state based on adjustable thresholds
def estado_rul(rul: float, crit_thr: int, warn_thr: int) -> str:
    if np.isnan(rul):
        return "⚪ Sin datos"
    if rul < crit_thr:
        return "🔴 Crítico"
    if rul < warn_thr:
        return "🟡 Precaución"
    return "🟢 Saludable"


state_label = estado_rul(prediction_val, critical_thr, warning_thr)

# Selected engine summary
st.title("Turbofan Engine Health Monitor")
st.markdown("**Vida útil remanente (RUL) estimada con LSTM**")
st.markdown(
    f"*Motor seleccionado: ID {selected_id}* | *Última actualización: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*"
)
st.markdown("---")

col1, col2, col3, col4 = st.columns([1, 1, 1, 1])

with col1:
    st.metric("Motor ID", selected_id)

with col2:
    st.metric("⏱️ Ciclo actual", current_cycle)

with col3:
    if np.isnan(prediction_val):
        st.metric("RUL Predicho", "N/A")
    else:
        delta = None
        if real_rul is not None:
            delta = f"{(prediction_val - real_rul):.1f}"
        st.metric("RUL Predicho", f"{prediction_val:.1f} ciclos", delta=delta)

    if real_rul is not None:
        st.caption(f"RUL Real: {real_rul:.1f} ciclos")

with col4:
    st.metric("Estado", state_label)

# RUL distribution for all engines
st.markdown("---")
st.subheader("Distribución de RUL de la flota")

all_pred_series = pd.Series(all_preds).dropna()
if all_pred_series.empty:
    st.warning("No hay predicciones disponibles para mostrar.")
else:
    col_left, col_right = st.columns([2, 1])

    with col_left:
        fig, ax = plt.subplots(figsize=(10, 4))
        sns.histplot(
            all_pred_series, bins=30, kde=True, ax=ax, color="#2b8cbe", alpha=0.7
        )

        # Add threshold lines
        ax.axvline(
            critical_thr,
            color="red",
            linestyle="--",
            linewidth=2,
            label=f"Crítico (<{critical_thr})",
        )
        ax.axvline(
            warning_thr,
            color="orange",
            linestyle="--",
            linewidth=2,
            label=f"Precaución (<{warning_thr})",
        )

        ax.set_xlabel("RUL predicho (ciclos)", fontsize=12)
        ax.set_ylabel("Número de motores", fontsize=12)
        ax.set_title("Distribución de RUL en la Flota", fontsize=14, fontweight="bold")
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)

    with col_right:
        # Summary KPIs
        n_total = len(engine_ids)
        n_nan = int(pd.Series(all_preds).isna().sum())
        n_critical = int((all_pred_series < critical_thr).sum())
        n_warning = int(
            ((all_pred_series >= critical_thr) & (all_pred_series < warning_thr)).sum()
        )
        n_healthy = int((all_pred_series >= warning_thr).sum())

        st.metric("Total de motores", n_total)
        st.metric("Sin predicción", n_nan)
        st.metric(
            "Críticos",
            n_critical,
            delta=f"{(n_critical/n_total*100):.1f}%",
            delta_color="inverse",
        )
        st.metric(
            "Precaución",
            n_warning,
            delta=f"{(n_warning/n_total*100):.1f}%",
            delta_color="off",
        )
        st.metric(
            "Saludables",
            n_healthy,
            delta=f"{(n_healthy/n_total*100):.1f}%",
            delta_color="normal",
        )

# Plot sensors (full window or subrange)
st.markdown("---")
st.subheader(f"Sensores del motor {selected_id}")

sensors_to_plot = st.multiselect(
    "Seleccione sensores para monitorear",
    options=available_sensors,
    default=default_sensors,
    help="Seleccione múltiples sensores para comparar su evolución temporal",
)

if sensors_to_plot:
    fig, ax = plt.subplots(figsize=(12, 5))
    for sensor in sensors_to_plot:
        if sensor not in engine_data_filtered.columns:
            continue
        ax.plot(
            engine_data_filtered["cycle"],
            engine_data_filtered[sensor],
            label=sensor,
            linewidth=2,
            alpha=0.8,
        )
    ax.set_xlabel("Ciclos", fontsize=12)
    ax.set_ylabel("Valor Normalizado del Sensor", fontsize=12)
    ax.set_title(
        f"Evolución Temporal de Sensores - Motor {selected_id}",
        fontsize=14,
        fontweight="bold",
    )
    ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)

    # Sensor statistics
    with st.expander("Estadísticas de los sensores"):
        sensor_stats = engine_data_filtered[sensors_to_plot].describe().T
        st.dataframe(sensor_stats, use_container_width=True)
else:
    st.info("Selecciona al menos un sensor.")

# Data table (all rows if requested)
st.markdown("---")
st.subheader("Datos del motor")

col_a, col_b = st.columns([2, 1])
with col_a:
    show_rows = st.selectbox(
        "Número de filas a mostrar",
        options=["Últimas 10", "Últimas 50", "Mostrar todo"],
        index=0,
    )
with col_b:
    export_data = st.checkbox("Exportar datos del motor", value=False)

if show_rows == "Últimas 10":
    display_df = engine_data_filtered.tail(10).reset_index(drop=True)
elif show_rows == "Últimas 50":
    display_df = engine_data_filtered.tail(50).reset_index(drop=True)
else:
    display_df = engine_data_filtered.reset_index(drop=True)

st.dataframe(display_df, use_container_width=True, height=300)

if export_data:
    # Option to download data
    csv = display_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Descargar datos como CSV",
        data=csv,
        file_name=f'motor_{selected_id}_data_{datetime.now().strftime("%Y%m%d")}.csv',
        mime="text/csv",
    )

# Engine summary table (predictions)
st.markdown("---")
st.subheader("RUL estimado por motor")

pred_df = pd.DataFrame(
    {
        "Motor ID": list(all_preds.keys()),
        "RUL Predicho (ciclos)": list(all_preds.values()),
    }
)
pred_df["RUL Predicho (ciclos)"] = pred_df["RUL Predicho (ciclos)"].astype(float)
pred_df["Estado"] = pred_df["RUL Predicho (ciclos)"].apply(
    lambda x: (
        estado_rul(x, critical_thr, warning_thr) if not np.isnan(x) else "⚪ Sin datos"
    )
)
pred_df = pred_df.sort_values("RUL Predicho (ciclos)")

# Filter by state
filter_col1, filter_col2 = st.columns([1, 3])
with filter_col1:
    filter_state = st.multiselect(
        "Filtrar por estado",
        options=["🔴 Crítico", "🟡 Precaución", "🟢 Saludable", "⚪ Sin datos"],
        default=["🔴 Crítico", "🟡 Precaución", "🟢 Saludable", "⚪ Sin datos"],
    )

# Apply filter
filtered_pred_df = pred_df[pred_df["Estado"].isin(filter_state)]

with filter_col2:
    st.info(f"Mostrando {len(filtered_pred_df)} de {len(pred_df)} motores")

# Show full table with pagination
st.dataframe(
    filtered_pred_df.reset_index(drop=True), use_container_width=True, height=400
)

# Export button
export_predictions = st.checkbox("Exportar predicciones completas", value=False)
if export_predictions:
    csv_preds = filtered_pred_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Descargar predicciones como CSV",
        data=csv_preds,
        file_name=f'rul_predictions_{datetime.now().strftime("%Y%m%d")}.csv',
        mime="text/csv",
    )

# Dashboard help
st.markdown("---")
st.header("Cómo leer el panel")

tab1, tab2, tab3 = st.tabs(
    ["Interpretación", "Comparación", "Limitaciones"]
)

with tab1:
    st.markdown(
        """
    El RUL estima cuántos ciclos quedan hasta la falla simulada.
    Los estados se calculan con los umbrales de la barra lateral.
    """
    )

with tab2:
    st.markdown(
        """
    Selecciona un motor para ver sus sensores y comparar la predicción
    con el RUL de referencia en su último ciclo.
    """
    )

with tab3:
    st.markdown(
        """
    El modelo usa los últimos 30 ciclos y fue entrenado con FD001,
    que simula una sola condición operativa. Devuelve una estimación
    puntual y requiere todas las variables esperadas.

    El notebook reutiliza datos de entrenamiento al evaluar el LSTM.
    El panel está pensado para explorar datos simulados.
    """
    )

# Footer: version and quick help
st.markdown("---")
st.caption(
    f"Dashboard v1.0 · NASA CMAPSS FD001 | "
    f"© 2026 Franklin Ramos | [Ver Documentación](README.md) | [Model Card](MODEL_CARD.md)"
)
st.caption(
    "Demostración con datos simulados."
)
