# Análisis de sentimiento financiero con FinBERT

[English version](./README.md)

Los notebooks clasifican textos financieros breves en inglés como `negative`, `neutral` o `positive`. Entrenan una regresión logística con TF-IDF como referencia y ajustan FinBERT. Las dos apps de Streamlit puntúan el texto según las coincidencias con listas de palabras clave positivas y negativas.

## Datos y evaluación

[Financial PhraseBank](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news) contiene frases financieras anotadas por sentimiento. El [notebook 01](./notebooks/01_eda_financial_phrasebank.ipynb) combina todos los niveles de acuerdo y conserva 4.838 frases únicas.

El [notebook 03](./notebooks/03_finbert_finetuning.ipynb) registra **87,8 % de exactitud** y **86,3 % de F1 macro** para FinBERT en las **968 frases** de la partición de evaluación del 20 %. El entrenamiento usó esa misma partición en cada época y para elegir el mejor punto de control.

El [notebook 05](./notebooks/05_final_evaluation.ipynb) compara la regresión logística con FinBERT en la partición de prueba de la regresión logística, que puede incluir frases del entrenamiento de FinBERT. La [ficha del modelo](./MODEL_CARD_ES.md) detalla la evaluación.

## Ejecución local

Clona el repositorio completo para incluir `portfolio_ui/`. Desde esta carpeta, inicia el panel y abre `http://localhost:8501`.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Usa `streamlit run dashboard/app.py` para abrir la segunda copia. El panel analiza textos individuales y lotes de titulares. Los 10 titulares de ejemplo se inventaron para la demostración.

![Panel de sentimiento financiero](../assets/proyecto3-dashboard.png)

Para usar FinBERT, instala PyTorch, Transformers, Datasets y Accelerate en el entorno de los notebooks. Ejecuta los notebooks 01 y 03 en orden y luego el [notebook 06](./notebooks/06_fastapi_inference.ipynb). Carga `models/finbert_final/` e inicia FastAPI en http://127.0.0.1:8000. Prueba `POST /predict` en http://127.0.0.1:8000/docs.

## Archivos

```text
financial-sentiment-analysis/
├── app.py
├── panel/
├── dashboard/
│   └── app.py
├── notebooks/
│   ├── 01_eda_financial_phrasebank.ipynb
│   ├── 02_baseline_model.ipynb
│   ├── 03_finbert_finetuning.ipynb
│   ├── 04_model_interpretability.ipynb
│   ├── 05_final_evaluation.ipynb
│   └── 06_fastapi_inference.ipynb
├── models/finbert_final/
├── MODEL_CARD.md / MODEL_CARD_ES.md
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
