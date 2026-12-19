# Análisis de sentimiento financiero con FinBERT

[English version](./README.md)

Los notebooks comparan una regresión logística con TF-IDF y un modelo FinBERT ajustado con Financial PhraseBank. Ambos clasifican frases financieras en inglés como negativas, neutras o positivas. El panel de Streamlit usa palabras clave y la API local usa el modelo ajustado.

```bash
pip install -r requirements.txt
streamlit run app.py
```

El panel se abre en `http://localhost:8501`. El README bilingüe contiene los resultados, las limitaciones y los pasos para usar la API. [Captura del panel](../assets/proyecto3-dashboard.png)

<details>
<summary>Referencias del texto anterior sobre abandono bancario</summary>

Esta carpeta conserva módulos de abandono bancario en `src/`. Las cifras y los ejemplos siguientes proceden de la descripción anterior y carecen de una evaluación de respaldo en esta carpeta.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit 1.0+](https://img.shields.io/badge/Streamlit-1.0+-red.svg)](https://streamlit.io)
[![XGBoost](https://img.shields.io/badge/XGBoost-Latest-green.svg)](https://xgboost.readthedocs.io)
[![Scikit-learn 1.0+](https://img.shields.io/badge/Scikit--learn-1.0+-orange.svg)](https://scikit-learn.org)

- La descripción citaba 10,000 clientes, 14 atributos, más de 20 características, ~20% de abandono y una división 80/20. La variable objetivo usaba 1 para abandono y 0 para retención. La probabilidad se expresaba en una escala de 0–100%. Entre los campos mencionados estaban `customer_id`, `credit_score` (300–850), `num_of_products` (1–4), `has_cr_card` (0/1), `is_active_member` (0/1) y `exited`.
- Los parámetros citados eran profundidad 5, tasa 0.1, 200 estimadores y `scale_pos_weight` 4.0 para XGBoost, 200 estimadores, profundidad 15 y mínimo 10 muestras por división para Random Forest, y C de 0.1 con penalización L2 para regresión logística.
- Las afirmaciones sobre segmentos incluían clientes mayores de 50 años, usuarios de 1 producto, abandono 3x entre inactivos, Alemania 32%, Francia 16%, saldos <10K o >150K y una comparación de 22% frente a 16% por género. Los perfiles propuestos eran 45–60 años, 0–2 años de antigüedad y 1 producto para riesgo alto, y 30–40 años, 3+ años, 2–3 productos y 50K–100K de saldo para bajo. Los umbrales eran <30%, 30–60% y >60%.

| Métrica citada | XGBoost | Random Forest | Ensamble |
| --- | --- | --- | --- |
| Exactitud | 85.2% | 84.1% | 86.5% |
| Precisión | 82.3% | 80.7% | 84.1% |
| Recall | 78.5% | 79.2% | 81.3% |
| F1 | 80.3% | 79.9% | 82.7% |
| ROC-AUC | 0.89 | 0.88 | 0.91 |

Las estimaciones de más del 86% de exactitud, 25–35% de reducción de abandono, ROI de 3.5x, 12% de falsos positivos y un costo de retención 5x menor eran afirmaciones sin evaluación adjunta. El ejemplo de ROI suponía 100,000 clientes, 20% de abandono y un valor por cliente de $2,500. Partía de 20,000 bajas y $50M de pérdida, estimaba detectar 17,000 bajas (85% de recall) y retener al 30% (5,100 clientes). Con $12.75M de ingresos y $100 por contacto ($1.7M), calculaba $11.05M netos y un ROI de 650%.

Archivos citados en la descripción anterior: `data/raw/bank_churn.csv`, `data/processed/churn_prepared.parquet`, `xgboost_model.pkl`, `random_forest_model.pkl`, `ensemble_model.pkl`, `scaler.pkl`, `feature_names.pkl`, `01_eda_churn.ipynb`, `02_feature_engineering.ipynb`, `03_model_baseline.ipynb`, `04_model_ensemble.ipynb`, `metrics_comparison.csv`, `feature_importance.csv`, `confusion_matrix.png` y `LICENSE`.

```bash
git clone https://github.com/frankliramos/Proyectos-portafolio.git
cd "Proyectos-portafolio/Proyecto 3"
```

```bash
python -m venv venv
source venv/bin/activate  # En Windows: venv\Scripts\activate
```

```python
from src.inference import ChurnPredictor
from src.data_loader import load_customer_data
from pathlib import Path

# Inicializar motor de predicción
project_root = Path(__file__).parent
predictor = ChurnPredictor(project_root)

# Cargar datos del cliente
customer_data = {
    'credit_score': 650,
    'geography': 'France',
    'gender': 'Female',
    'age': 42,
    'tenure': 5,
    'balance': 125000,
    'num_of_products': 2,
    'has_cr_card': 1,
    'is_active_member': 1,
    'estimated_salary': 75000
}

# Predecir probabilidad de abandono
churn_prob = predictor.predict_proba(customer_data)
print(f"Probabilidad de Abandono: {churn_prob:.1%}")

# Obtener clasificación de riesgo
risk_level = predictor.classify_risk(churn_prob)
print(f"Nivel de Riesgo: {risk_level}")
```

```python
import pandas as pd

# Cargar base de datos de clientes
customers_df = pd.read_csv('data/customer_database.csv')

# Predecir para todos los clientes
predictions = predictor.predict_batch(customers_df)

# Agregar predicciones al DataFrame
customers_df['churn_probability'] = predictions
customers_df['risk_level'] = customers_df['churn_probability'].apply(
    predictor.classify_risk
)

# Identificar clientes de alto riesgo
high_risk = customers_df[customers_df['risk_level'] == 'High']
high_risk.to_csv('high_risk_customers.csv', index=False)

print(f"Clientes de alto riesgo: {len(high_risk)}")
```

Referencias citadas en esa descripción: Kaggle Bank Customer Churn Dataset (2023), Lemmens y Croux (2006), Neslin et al. (2006) y Bain & Company (2024). [Portafolio](https://github.com/frankliramos/Proyectos-portafolio) · [LinkedIn](#)

</details>
