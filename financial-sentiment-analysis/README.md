# Financial sentiment analysis with FinBERT

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red.svg)](https://streamlit.io)
[![Hugging Face](https://img.shields.io/badge/HuggingFace-FinBERT-yellow.svg)](https://huggingface.co/ProsusAI/finbert)

[Versión en español](./README_ES.md)

## English

The notebooks classify short English financial texts as `negative`, `neutral` or `positive`. They train a TF-IDF logistic regression baseline, fine-tune FinBERT, and show how to serve it locally with FastAPI. The two Streamlit apps use keyword rules.

### Data and results

The project uses Financial PhraseBank (Malo et al., 2014). The dataset was previously described as 4,840 sentences from the ≥75% agreement subset. The saved EDA output shows that the notebook combines all agreement files and keeps 4,838 unique sentences. [Dataset on Kaggle](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news)

The saved output of `05_final_evaluation.ipynb` reports accuracy and macro F1 of 0.753444 and 0.712601 for logistic regression, and 0.926997 and 0.907566 for FinBERT. The notebooks create their splits separately, so the final comparison does not establish that every test sentence was unseen by FinBERT.

![Financial sentiment dashboard](../assets/proyecto3-dashboard.png)

The earlier comparison below has no matching evaluation in the notebooks. The estimates of 1,000+ news items per day and a 25–35% productivity increase also have no measurement in this project.

| Model | Accuracy | Macro F1 | ROC-AUC |
| --- | --- | --- | --- |
| Logistic regression (TF-IDF) | 71.2% | 68.9% | — |
| DistilBERT without fine-tuning | 74.8% | 72.1% | — |
| Base FinBERT without fine-tuning | 82.1% | 80.6% | — |
| Fine-tuned FinBERT | 87.3% | 86.1% | 0.94 |

[Model card](./MODEL_CARD.md)

### Files

```text
financial-sentiment-analysis/ (formerly Proyecto 3)
├── app.py
├── dashboard/
│   └── app.py
├── notebooks/
│   ├── 01_eda_financial_phrasebank.ipynb
│   ├── 02_baseline_model.ipynb
│   ├── 03_finbert_finetuning.ipynb
│   ├── 04_model_interpretability.ipynb
│   ├── 05_final_evaluation.ipynb
│   └── 06_fastapi_inference.ipynb
├── models/
├── MODEL_CARD.md
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── models.py
│   ├── feature_engineering.py
│   └── inference.py
└── requirements.txt
```

### Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

`streamlit run dashboard/app.py` opens the second copy of the dashboard. To use FinBERT, run the notebooks in order. With the saved model in place, `06_fastapi_inference.ipynb` starts the API at http://127.0.0.1:8000 and serves interactive docs at http://127.0.0.1:8000/docs.

## Español

Los notebooks clasifican frases financieras en inglés como `negative`, `neutral` o `positive`. Entrenan una regresión logística con TF-IDF como referencia, ajustan FinBERT y muestran cómo usarlo con una API local. Las dos apps de Streamlit clasifican por palabras clave.

### Datos y resultados

La descripción anterior atribuía 4,840 frases al subconjunto con acuerdo ≥75%. La salida guardada del análisis exploratorio muestra que se combinaron los archivos de todos los niveles de acuerdo y quedaron 4,838 frases únicas.

En `05_final_evaluation.ipynb`, la regresión logística obtuvo 0.753444 de exactitud y 0.712601 de F1 macro. FinBERT obtuvo 0.926997 y 0.907566. Como cada notebook genera sus particiones por separado, esta comparación no garantiza que todas las frases de prueba fueran nuevas para FinBERT.

La tabla anterior conserva las cifras sin evaluación asociada. Las estimaciones de 1,000+ noticias al día y de 25–35% de mejora en productividad tampoco se midieron en este proyecto.

### Ejecución local

```bash
pip install -r requirements.txt
streamlit run app.py
```

Para usar el modelo ajustado, ejecuta los notebooks en orden y consulta la API en http://127.0.0.1:8000/docs.
