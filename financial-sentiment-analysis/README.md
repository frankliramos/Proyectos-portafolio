# Financial sentiment analysis with FinBERT

[Versión en español](./README_ES.md)

The notebooks classify short English financial texts as `negative`, `neutral` or `positive`. They train a TF-IDF logistic regression baseline and fine-tune FinBERT. Both Streamlit apps score text by matching words against positive and negative keyword lists.

## Data and evaluation

[Financial PhraseBank](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news) contains financial sentences annotated for sentiment. [Notebook 01](./notebooks/01_eda_financial_phrasebank.ipynb) combines all agreement levels and keeps 4,838 unique sentences.

[Notebook 03](./notebooks/03_finbert_finetuning.ipynb) reports **87.8% accuracy** and **86.3% macro F1** for FinBERT on the **968 sentences** in the 20% evaluation split. The trainer used this same split at each epoch and to select the best checkpoint.

[Notebook 05](./notebooks/05_final_evaluation.ipynb) compares logistic regression with FinBERT on the logistic regression test split, which may overlap with FinBERT's training data. See the [model card](./MODEL_CARD.md) for the evaluation details.

## Run locally

Clone the full repository to include `portfolio_ui/`. From this directory, start the dashboard and open `http://localhost:8501`.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Use `streamlit run dashboard/app.py` for the second copy. The panel analyzes individual texts and batches of headlines. Its 10 sample headlines were made up for the demo.

![Financial sentiment dashboard](../assets/proyecto3-dashboard.png)

For FinBERT inference, install PyTorch, Transformers, Datasets and Accelerate in the notebook environment. Run notebooks 01 and 03 in order, then [notebook 06](./notebooks/06_fastapi_inference.ipynb). It loads `models/finbert_final/` and starts FastAPI at http://127.0.0.1:8000. Try `POST /predict` at http://127.0.0.1:8000/docs.

## Files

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
