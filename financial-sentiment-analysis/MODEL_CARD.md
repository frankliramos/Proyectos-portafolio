# FinBERT for financial sentiment

Franklin Ramos, March 2026 · v1.0  
Model card format based on [Google Model Cards](https://modelcards.withgoogle.com/about) and Mitchell et al. (2019), *Model Cards for Model Reporting*.

## Model and data

The fine-tuning notebook starts from the BERT-based checkpoint `ProsusAI/finbert` and uses Hugging Face Transformers and PyTorch. It assigns one of 3 labels to short English financial texts: `positive`, `negative` or `neutral`. The previous card listed MIT for the project and CC BY 4.0 for the weights. See the [base checkpoint](https://huggingface.co/ProsusAI/finbert) for its terms.

Financial PhraseBank (Malo et al., 2014) contains financial sentences annotated for sentiment. The EDA notebook combines the agreement files and deduplicates sentences. Its output shows 4,838 unique rows. The previous description of 4,840 sentences at ≥75% agreement, with ~28% positive, ~26% negative, ~46% neutral and an average of ~22 tokens, does not describe that run. [Dataset on Kaggle](https://www.kaggle.com/datasets/ankurzing/sentiment-analysis-for-financial-news)

The architecture listed for the base model is 12 layers, 768 hidden dimensions, 12 attention heads and ~110M parameters. A `Linear(768 → 3)` head produces class logits, which are converted to scores with softmax at inference. The fine-tuning notebook uses 3 epochs, learning rate 2e-5, batch size 16 and weight decay 0.01. Its saved run used NVIDIA CUDA. The notebook uses an 80% / 20% split without explicit stratification and truncates training inputs at 128 tokens. Inference examples allow up to 512 tokens. The earlier description of stratification and AdamW with 10% linear warmup is unconfirmed by the notebook settings.

## Evaluation

The fine-tuning notebook reports 0.878099173553719 accuracy and 0.8625797063484448 macro F1 on its evaluation split. Macro F1 gives each class equal weight. See `notebooks/04_model_interpretability.ipynb` for examples of token attribution with SHAP.

The figures below appeared in the earlier card. The notebooks do not reproduce these tables, so they should not be used as validation results.

| Accuracy | Macro F1 | Weighted F1 | Macro ROC-AUC (OvR) |
| --- | --- | --- | --- |
| 87.3% | 86.1% | 87.0% | 0.94 |

| Class | Precision | Recall | F1 | Support |
| --- | --- | --- | --- | --- |
| Positive | 0.903 | 0.916 | 0.909 | 462 |
| Negative | 0.892 | 0.887 | 0.889 | 425 |
| Neutral | 0.905 | 0.920 | 0.912 | 513 |

| Model | Accuracy | Macro F1 |
| --- | --- | --- |
| Logistic regression (TF-IDF) | 71.2% | 68.9% |
| DistilBERT without fine-tuning | 74.8% | 72.1% |
| Base FinBERT without fine-tuning | 82.1% | 80.6% |
| Fine-tuned FinBERT | 87.3% | 86.1% |

## Limitations

The notebooks use English financial sentences. They do not evaluate other languages, informal posts or long documents (>512 tokens). They also do not measure the effects of domain shift, numeric-heavy input or scores on sentences under 5 words. The earlier ~15% accuracy drop on social media and the ~3% figure for negation cases have no supporting evaluation here. The test split in the final comparison can overlap with FinBERT's training split because the notebooks partition the data independently.

## Local inference

`notebooks/06_fastapi_inference.ipynb` serves the saved model locally through FastAPI and a Hugging Face pipeline. The project has no benchmark for the earlier latency estimates (~120 ms/sentence on CPU and ~20 ms/sentence on GPU), the suggested `batch_size=32` on an 8GB GPU, or the storage estimates (~440 MB or ~110 MB with INT8). The suggested retraining trigger (accuracy drop > 3%) and score cutoff (`max_score < 0.60`) were not evaluated.

## References

1. Malo, P., Sinha, A., Korhonen, P., Wallenius, J., & Takala, P. (2014). *Good debt or bad debt: Detecting semantic orientations in economic texts*. JASIST.
2. Araci, D. (2019). *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models*. arXiv:1908.10063.
3. Devlin, J. et al. (2019). *BERT: Pre-training of Deep Bidirectional Transformers*. NAACL.
