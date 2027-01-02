# FinBERT para análisis de sentimiento financiero

[English version](./MODEL_CARD.md)

Franklin Ramos · v1.0 · marzo de 2026 · [Formato de la ficha](https://modelcards.withgoogle.com/about)

## Modelo y datos

El modelo clasifica textos financieros breves en inglés como `positive`, `negative` o `neutral`. El notebook de ajuste usa PyTorch y Hugging Face Transformers con el [modelo base ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert). Asigna las etiquetas `negative=0`, `neutral=1` y `positive=2` y convierte los logits en puntuaciones con softmax.

La preparación de [Financial PhraseBank](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news) combina los archivos de todos los niveles de acuerdo y elimina duplicados. El notebook 01 registra 4.838 frases únicas.

## Entrenamiento y evaluación

El notebook 03 divide los datos limpios al azar con la semilla 42. Destina el 80 % al entrenamiento y el 20 % a la evaluación. Trunca las entradas a 128 tokens y entrena durante 3 épocas con lotes de 16, tasa de aprendizaje de 2e-5 y decaimiento de pesos de 0,01.

No se publica la exactitud de FinBERT en Financial PhraseBank. ProsusAI/finbert ya se había entrenado con esos datos, así que las frases de evaluación no son nuevas para el modelo. Además, el [notebook 03](./notebooks/03_finbert_finetuning.ipynb) usó su partición de evaluación para elegir el mejor punto de control.

En el notebook 05, la regresión logística alcanza una exactitud de 0,753444 y un F1 macro de 0,712601 en sus 726 frases de prueba. El F1 macro da el mismo peso a las tres clases.

## Limitaciones y uso

Falta evaluar FinBERT con frases etiquetadas que no haya visto en el entrenamiento. También queda por medir el rendimiento en otros idiomas, publicaciones informales y documentos largos. El [notebook 04](./notebooks/04_model_interpretability.ipynb) ilustra la contribución de cada token con SHAP.

El [notebook 06](./notebooks/06_fastapi_inference.ipynb) sirve el modelo ajustado desde `models/finbert_final/` mediante FastAPI.

El panel de Streamlit no usa el modelo ajustado. Ejecuta los pesos públicos de [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert/tree/0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031), fijados en la revisión `0bc2ac1`, cuyas etiquetas son `positive=0`, `negative=1` y `neutral=2`. `finbert.py` ejecuta la inferencia con PyTorch. Las entradas se truncan a 512 tokens. Las listas de palabras sirven de comparación y siguen disponibles si el modelo no se puede cargar.

La prueba que compara las probabilidades de FinBERT con los valores de referencia de Transformers solo se ejecuta si el modelo está en la caché local y están instalados PyTorch, huggingface_hub y tokenizers. En la CI se omite esta prueba.

## Licencia

ProsusAI/finbert es obra de Prosus AI y se distribuye con la licencia [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), que no permite el uso comercial y exige que los derivados, como el modelo ajustado, mantengan la misma licencia.

## Referencias

1. Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). *Good debt or bad debt: Detecting semantic orientations in economic texts*. JASIST.
2. Araci, D. (2019). *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models*. arXiv:1908.10063.
3. Devlin, J. et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers*. NAACL.
