# FinBERT for financial sentiment

[Versión en español](./MODEL_CARD_ES.md)

Franklin Ramos · v1.0 · March 2026 · [Model card format](https://modelcards.withgoogle.com/about)

## Model and data

The model classifies short English financial texts as `positive`, `negative` or `neutral`. The fine-tuning notebook uses PyTorch and Hugging Face Transformers with the [ProsusAI/finbert checkpoint](https://huggingface.co/ProsusAI/finbert). It maps the labels to `negative=0`, `neutral=1` and `positive=2` and converts logits to scores with softmax.

The [Financial PhraseBank](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news) preparation combines all agreement files and removes duplicates. Notebook 01 reports 4,838 unique sentences.

## Training and evaluation

Notebook 03 randomly splits the cleaned data into 80% for training and 20% for evaluation with seed 42. It truncates inputs at 128 tokens and trains for 3 epochs with batch size 16, learning rate 2e-5 and weight decay 0.01.

FinBERT accuracy on Financial PhraseBank is not reported. ProsusAI/finbert was already trained on that dataset, so the evaluation sentences are not new to the model. [Notebook 03](./notebooks/03_finbert_finetuning.ipynb) also used its evaluation split to select the best checkpoint.

In notebook 05, logistic regression reaches an accuracy of 0.753444 and a macro F1 of 0.712601 on its 726 test sentences. Macro F1 weights all three classes equally.

## Limitations and use

FinBERT still needs an evaluation on labeled sentences it has not seen in training. Performance on other languages, informal posts and long documents remains unmeasured. [Notebook 04](./notebooks/04_model_interpretability.ipynb) illustrates token attribution with SHAP.

[Notebook 06](./notebooks/06_fastapi_inference.ipynb) serves the fine-tuned model from `models/finbert_final/` via FastAPI.

The Streamlit dashboard does not use the fine-tuned model. It runs the public [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert/tree/0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031) weights, pinned to revision `0bc2ac1`, whose labels are `positive=0`, `negative=1` and `neutral=2`. `finbert.py` runs inference with PyTorch. Inputs are truncated at 512 tokens. The word lists are shown for comparison and stay available if the model cannot be loaded.

The test that compares FinBERT probabilities with reference values from Transformers runs only when the model is in the local cache and PyTorch, huggingface_hub and tokenizers are installed. CI skips this test.

## License

ProsusAI/finbert was created by Prosus AI and is distributed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), which does not allow commercial use and requires derivatives, such as the fine-tuned model, to keep the same license.

## References

1. Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). *Good debt or bad debt: Detecting semantic orientations in economic texts*. JASIST.
2. Araci, D. (2019). *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models*. arXiv:1908.10063.
3. Devlin, J. et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers*. NAACL.
