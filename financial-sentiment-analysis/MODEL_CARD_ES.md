# FinBERT para análisis de sentimiento financiero

[English version](./MODEL_CARD.md)

Franklin Ramos · v1.0 · marzo de 2026 · [Formato de la ficha](https://modelcards.withgoogle.com/about)

## Modelo y datos

El modelo clasifica textos financieros breves en inglés como `positive`, `negative` o `neutral`. El notebook de ajuste usa PyTorch y Hugging Face Transformers con el [modelo base ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert). Asigna las etiquetas `negative=0`, `neutral=1` y `positive=2` y convierte los logits en puntuaciones con softmax.

La preparación de [Financial PhraseBank](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news) combina los archivos de todos los niveles de acuerdo y elimina duplicados. El notebook 01 registra 4.838 frases únicas.

## Entrenamiento y evaluación

El notebook 03 divide los datos limpios al azar con la semilla 42. Destina el 80 % al entrenamiento y el 20 % a la evaluación. Trunca las entradas a 128 tokens y entrena durante 3 épocas con lotes de 16, tasa de aprendizaje de 2e-5 y decaimiento de pesos de 0,01.

El [notebook 03](./notebooks/03_finbert_finetuning.ipynb) registra **87,8 % de exactitud** y **86,3 % de F1 macro** para FinBERT en las **968 frases** de la partición de evaluación del 20 %. El entrenamiento usó esa misma partición en cada época y para elegir el mejor punto de control. El F1 macro da el mismo peso a las tres clases.

El notebook 05 usa las 726 frases de la partición de prueba de la regresión logística, que puede incluir frases del entrenamiento de FinBERT. La comparación guardada registra una exactitud y un F1 macro de 0,753444 y 0,712601 para la regresión logística y de 0,926997 y 0,907566 para FinBERT. Estos valores corresponden solo a esa comparación.

## Limitaciones y uso

La evaluación abarca frases financieras breves en inglés. Queda por medir el rendimiento en otros idiomas, publicaciones informales y documentos largos. El [notebook 04](./notebooks/04_model_interpretability.ipynb) ilustra la contribución de cada token con SHAP.

El [notebook 06](./notebooks/06_fastapi_inference.ipynb) sirve el modelo ajustado desde `models/finbert_final/` mediante FastAPI. El panel de Streamlit usa listas de palabras clave positivas y negativas. Los resultados anteriores corresponden a los modelos de los notebooks.

## Referencias

1. Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). *Good debt or bad debt: Detecting semantic orientations in economic texts*. JASIST.
2. Araci, D. (2019). *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models*. arXiv:1908.10063.
3. Devlin, J. et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers*. NAACL.
