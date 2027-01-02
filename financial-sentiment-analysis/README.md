# Financial sentiment analysis with FinBERT

[Versión en español](./README_ES.md)

The notebooks classify short English financial texts as `negative`, `neutral` or `positive`. They train a TF-IDF logistic regression baseline and fine-tune FinBERT. Both Streamlit apps run the public [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert/tree/0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031) model and compare it with counting words from positive and negative lists.

## Data and evaluation

[Financial PhraseBank](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news) contains financial sentences annotated for sentiment. [Notebook 01](./notebooks/01_eda_financial_phrasebank.ipynb) combines all agreement levels and keeps 4,838 unique sentences.

FinBERT accuracy on Financial PhraseBank is not reported here. ProsusAI/finbert, the starting point of [notebook 03](./notebooks/03_finbert_finetuning.ipynb), was already trained on that dataset, so its evaluation sentences are not new to the model.

The logistic regression in [notebook 05](./notebooks/05_final_evaluation.ipynb) reaches **75.3% accuracy** and **71.3% macro F1** on its 726 test sentences. See the [model card](./MODEL_CARD.md) for the evaluation details.

The test that compares FinBERT probabilities with reference values from Transformers runs only when the model is in the local cache and PyTorch, huggingface_hub and tokenizers are installed. CI skips this test.

## Run locally

Clone the full repository to include `portfolio_ui/`. From this directory, start the dashboard and open `http://localhost:8501`.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Use `streamlit run dashboard/app.py` for the second copy. The panel analyzes individual texts and batches of up to 100 headlines. Its 10 sample headlines were made up for the demo and are too few to measure accuracy.

The first visit downloads the model from Hugging Face (438 MB). It runs on CPU. If it cannot be loaded, the panel says so and uses only the word lists.

![Financial sentiment dashboard](../assets/proyecto3-dashboard.png)

To serve the fine-tuned model from the notebooks, install PyTorch, Transformers, Datasets and Accelerate in the notebook environment. Run notebooks 01 and 03 in order, then [notebook 06](./notebooks/06_fastapi_inference.ipynb). It loads `models/finbert_final/` and starts FastAPI at http://127.0.0.1:8000. Try `POST /predict` at http://127.0.0.1:8000/docs.

## Files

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

## Model license

[ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert/tree/0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031) was created by Prosus AI and is distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), which does not allow commercial use. The dashboard uses the weights unmodified, and this repository does not include them.
