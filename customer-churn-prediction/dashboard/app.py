import json
import streamlit as st
import pandas as pd
import sys
from pathlib import Path

root_path = Path(__file__).parent.parent
sys.path.append(str(root_path))

from src.config import BASE_DIR, MODELS_DIR
from src.data_loader import load_raw_data
from src.preprocessing import get_train_test_splits, load_preprocessor, preprocess_data
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Sistema de Predicción de Churn", layout="wide"
)


@st.cache_resource
def load_data_and_model(metadata_json):
    metadata = json.loads(metadata_json)
    model_path = MODELS_DIR / metadata["model_file"]
    model = XGBClassifier()
    model.load_model(model_path)
    encoder = load_preprocessor(model_path)

    df_ml = preprocess_data(load_raw_data(), encode=False)
    _, X_test, _, y_test = get_train_test_splits(
        df_ml,
        target=metadata["target"],
        test_size=metadata["test_size"],
        random_state=metadata["random_state"],
    )
    probs = model.predict_proba(encoder.transform(X_test))[:, 1]
    return model, encoder, metadata, probs, y_test

st.title("Sistema de Predicción de Churn - Telecomunicaciones")
st.markdown("---")

try:
    results = json.loads((BASE_DIR / "results" / "metrics.json").read_text(encoding="utf-8"))
except FileNotFoundError:
    results = None
    st.warning("Falta results/metrics.json. Genéralo con python -m src.pipeline.")

try:
    metadata_json = (MODELS_DIR / "metadata.json").read_text(encoding="utf-8")
    model, encoder, metadata, probs, y_test = load_data_and_model(metadata_json)
except FileNotFoundError as error:
    st.error(f"Falta un archivo para abrir el panel. {error}")
    st.stop()

if results is not None and results["model_file"] != metadata["model_file"]:
    results = None
    st.warning("Las métricas guardadas corresponden a otro modelo. Ejecuta python -m src.pipeline.")

if results is not None:
    test_metrics = results["test"]
    recall = test_metrics["classification_report"]["Churn"]["recall"]
    col1, col2, col3 = st.columns(3)
    col1.metric("ROC-AUC", f"{test_metrics['roc_auc']:.4f}")
    col2.metric("Recall Churn", f"{recall:.0%}")
    col3.metric("Tasa de Churn", f"{test_metrics['churn_rate']:.1%}")

    scenario = results["business_scenario"]
    low, high = scenario["net_savings_annualized"]
    success_low, success_high = scenario["success_rate"]
    cost_low, cost_high = scenario["offer_cost_share_of_monthly_charge"]
    months = scenario["annualization_months"]
    st.markdown(
        "**Ahorro neto anualizado en test (escenario sin verificar)** "
        f"{low:,.2f} a {high:,.2f} USD"
    )
    st.caption(
        f"El escenario supone {success_low:.0%}–{success_high:.0%} de éxito en retención, "
        f"{cost_low:.0%}–{cost_high:.0%} del cargo mensual por cada oferta "
        f"(incluidos los falsos positivos) y {months} meses equivalentes."
    )

st.markdown("---")

tab1, tab2, tab3 = st.tabs(
    ["Análisis General", "Predicción Individual", "Segmentación"]
)

with tab1:
    st.header("Distribución de Riesgo de Churn")

    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(probs, bins=50, color="#FF6B6B", edgecolor="black", alpha=0.7)
        ax.set_xlabel("Probabilidad de Churn", fontsize=12)
        ax.set_ylabel("Número de Clientes", fontsize=12)
        ax.set_title("Distribución de Probabilidades de Churn", fontsize=14)
        ax.axvline(
            metadata["decision_threshold"], color="red", linestyle="--", label="Umbral de Decisión"
        )
        ax.legend()
        st.pyplot(fig)

    with col2:
        risk_segments = pd.cut(
            probs,
            bins=[0, 0.3, 0.7, 1.0],
            labels=["Bajo", "Medio", "Alto"],
            include_lowest=True,
        )
        risk_counts = risk_segments.value_counts().sort_index()

        fig, ax = plt.subplots(figsize=(8, 5))
        colors = ["#4ECDC4", "#FFE66D", "#FF6B6B"]
        risk_counts.plot(kind="bar", ax=ax, color=colors, edgecolor="black")
        ax.set_xlabel("Segmento de Riesgo", fontsize=12)
        ax.set_ylabel("Número de Clientes", fontsize=12)
        ax.set_title("Segmentación de Clientes por Riesgo", fontsize=14)
        ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
        st.pyplot(fig)

    st.markdown("---")

    if results is not None and results["feature_importance"]["gain"]:
        st.subheader("Variables Más Importantes")
        feature_df = pd.DataFrame(
            results["feature_importance"]["gain"][:10], columns=["Feature", "Importance"]
        )

        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(data=feature_df, x="Importance", y="Feature", palette="viridis", ax=ax)
        ax.set_title("Top 10 Variables por Gain", fontsize=14)
        st.pyplot(fig)

with tab2:
    st.header("Simulador de Predicción Individual")

    categories = metadata["category_mapping"]
    internet_service = st.selectbox("Internet Service", categories["Internet Service"])
    inputs = {"Internet Service": internet_service}

    with st.form("churn_prediction"):
        columns = st.columns(2)
        for index, name in enumerate(metadata["input_columns"]):
            if name == "Internet Service":
                continue

            with columns[index % 2]:
                if name in categories:
                    options = categories[name]
                    if internet_service == "No" and "No internet service" in options:
                        inputs[name] = st.selectbox(
                            name, ["No internet service"], disabled=True
                        )
                    else:
                        inputs[name] = st.selectbox(
                            name, [option for option in options if option != "No internet service"]
                        )
                elif name == "Senior Citizen":
                    inputs[name] = st.selectbox(name, [0, 1])
                elif name == "Tenure Months":
                    inputs[name] = st.number_input(name, min_value=0, step=1)
                else:
                    inputs[name] = st.number_input(name, min_value=0.0)

        submitted = st.form_submit_button("Predecir Riesgo")

    if submitted:
        input_df = pd.DataFrame([inputs], columns=metadata["input_columns"])
        sample_prob = model.predict_proba(encoder.transform(input_df))[0, 1]

        st.markdown("---")

        if sample_prob < 0.3:
            risk_label = "Bajo riesgo"
            recommendation = (
                "Mantener el plan de fidelización."
            )
        elif sample_prob < 0.7:
            risk_label = "Riesgo medio"
            recommendation = (
                "Hacer seguimiento y considerar un correo con beneficios."
            )
        else:
            risk_label = "Alto riesgo"
            recommendation = "Llamar cuanto antes y ofrecer un beneficio personalizado."

        col1, col2 = st.columns([1, 2])

        with col1:
            st.metric(label="Probabilidad de Churn", value=f"{sample_prob*100:.1f}%")
            st.markdown(f"### {risk_label}")

        with col2:
            st.info(recommendation)

with tab3:
    st.header("Análisis de Segmentación")

    segment_df = pd.DataFrame(
        {
            "Probabilidad": probs,
            "Real_Churn": y_test.values,
            "Segmento": pd.cut(
                probs,
                bins=[0, 0.3, 0.7, 1.0],
                labels=["Bajo", "Medio", "Alto"],
                include_lowest=True,
            ),
        }
    )

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Distribución por Segmento")
        segment_counts = segment_df["Segmento"].value_counts()
        st.dataframe(segment_counts.to_frame("Clientes"))

    with col2:
        st.subheader("Tasa de Churn Real por Segmento")
        churn_by_segment = segment_df.groupby("Segmento")["Real_Churn"].mean() * 100
        st.dataframe(churn_by_segment.to_frame("Churn Rate (%)"))

    st.markdown("---")

    st.subheader("Estrategias de Retención Recomendadas")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### Bajo Riesgo")
        st.markdown(
            """
        - Programa de fidelización
        - Cross-selling de servicios
        - Comunicación regular
        """
        )

    with col2:
        st.markdown("### Riesgo Medio")
        st.markdown(
            """
        - Campaña de email personalizada
        - Encuesta de satisfacción
        - Beneficios exclusivos
        """
        )

    with col3:
        st.markdown("### Alto Riesgo")
        st.markdown(
            """
        - Contacto telefónico inmediato
        - Oferta especial personalizada
        - Upgrade a contrato anual
        """
        )
