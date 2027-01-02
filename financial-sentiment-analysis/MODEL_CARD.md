# FinBERT for financial sentiment

[Versión en español](./MODEL_CARD_ES.md)

Franklin Ramos · v1.0 · March 2026 · [Model card format](https://modelcards.withgoogle.com/about)

## Model and data

The model classifies short English financial texts as `positive`, `negative` or `neutral`. The fine-tuning notebook uses PyTorch and Hugging Face Transformers with the [ProsusAI/finbert checkpoint](https://huggingface.co/ProsusAI/finbert). It maps the labels to `negative=0`, `neutral=1` and `positive=2` and converts logits to scores with softmax.

The [Financial PhraseBank](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news) preparation combines all agreement files and removes duplicates. Notebook 01 reports 4,838 unique sentences.

## Training and evaluation

Notebook 03 randomly splits the cleaned data into 80% for training and 20% for evaluation with seed 42. It truncates inputs at 128 tokens and trains for 3 epochs with batch size 16, learning rate 2e-5 and weight decay 0.01.

[Notebook 03](./notebooks/03_finbert_finetuning.ipynb) reports **87.8% accuracy** and **86.3% macro F1** for FinBERT on the **968 sentences** in the 20% evaluation split. The trainer used this same split at each epoch and to select the best checkpoint. Macro F1 weights all three classes equally.

Notebook 05 uses the 726 sentences in the logistic regression test split, which may overlap with FinBERT training. Its saved comparison reports accuracy and macro F1 of 0.753444 and 0.712601 for logistic regression and 0.926997 and 0.907566 for FinBERT. These values describe that comparison only.

## Limitations and use

The evaluation covers short financial sentences in English. Performance on other languages, informal posts and long documents remains unmeasured. [Notebook 04](./notebooks/04_model_interpretability.ipynb) illustrates token attribution with SHAP.

[Notebook 06](./notebooks/06_fastapi_inference.ipynb) serves the fine-tuned model from `models/finbert_final/` via FastAPI. The Streamlit dashboard uses positive and negative keyword lists. The results above apply to the notebook models.

## References

1. Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). *Good debt or bad debt: Detecting semantic orientations in economic texts*. JASIST.
2. Araci, D. (2019). *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models*. arXiv:1908.10063.
3. Devlin, J. et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers*. NAACL.
