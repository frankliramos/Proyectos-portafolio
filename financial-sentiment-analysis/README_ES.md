# Análisis de sentimiento financiero con FinBERT

[English version](./README.md)

Los notebooks clasifican textos financieros breves en inglés como `negative`, `neutral` o `positive`. Entrenan una regresión logística con TF-IDF como referencia y ajustan FinBERT. Las dos apps de Streamlit ejecutan el modelo público [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert/tree/0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031) y lo comparan con contar palabras de listas positivas y negativas.

## Datos y evaluación

[Financial PhraseBank](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news) contiene frases financieras anotadas por sentimiento. El [notebook 01](./notebooks/01_eda_financial_phrasebank.ipynb) combina todos los niveles de acuerdo y conserva 4.838 frases únicas.

Aquí no se publica la exactitud de FinBERT en Financial PhraseBank. ProsusAI/finbert, el punto de partida del [notebook 03](./notebooks/03_finbert_finetuning.ipynb), ya se había entrenado con esos datos, así que las frases de evaluación no son nuevas para el modelo.

La regresión logística del [notebook 05](./notebooks/05_final_evaluation.ipynb) alcanza **75,3 % de exactitud** y **71,3 % de F1 macro** en sus 726 frases de prueba. La [ficha del modelo](./MODEL_CARD_ES.md) detalla la evaluación.

La prueba que compara las probabilidades de FinBERT con los valores de referencia de Transformers solo se ejecuta si el modelo está en la caché local y están instalados PyTorch, huggingface_hub y tokenizers. En la CI se omite esta prueba.

## Ejecución local

Clona el repositorio completo para incluir `portfolio_ui/`. Desde esta carpeta, inicia el panel y abre `http://localhost:8501`.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Usa `streamlit run dashboard/app.py` para abrir la segunda copia. El panel analiza textos individuales y lotes de hasta 100 titulares. Los 10 titulares de ejemplo se inventaron para la demostración y son muy pocos para medir la exactitud.

La primera visita descarga el modelo de Hugging Face (438 MB). Se ejecuta en CPU. Si no se puede cargar, el panel lo indica y usa solo las listas de palabras.

![Panel de sentimiento financiero](../assets/proyecto3-dashboard.png)

Para servir el modelo ajustado en los notebooks, instala PyTorch, Transformers, Datasets y Accelerate en el entorno de los notebooks. Ejecuta los notebooks 01 y 03 en orden y luego el [notebook 06](./notebooks/06_fastapi_inference.ipynb). Carga `models/finbert_final/` e inicia FastAPI en http://127.0.0.1:8000. Prueba `POST /predict` en http://127.0.0.1:8000/docs.

## Archivos

```text
financial-sentiment-analysis/
├── app.py
├── finbert.py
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

## Licencia del modelo

[ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert/tree/0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031) es obra de Prosus AI y se distribuye con la licencia [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), que no permite el uso comercial. El panel usa los pesos sin modificar y este repositorio no los incluye.
