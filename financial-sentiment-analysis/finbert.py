"""FinBERT (ProsusAI/finbert, CC BY-NC-SA 4.0) en CPU, solo con PyTorch y el tokenizador.

Repite el cálculo de BertForSequenceClassification sin cargar transformers, que sumaba unos 350 MB.
"""
import contextlib
import os
from pathlib import Path

MODEL = "ProsusAI/finbert"
REVISION = "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"
LABELS = ["positive", "negative", "neutral"]  # el orden de salida del modelo
LAYERS, HEADS, WIDTH = 12, 12, 768


def load():
    """Descarga el modelo la primera vez y devuelve una función: lista de textos -> probabilidades por clase."""
    import torch
    import torch.nn.functional as F
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors

    vocabulary, path = (hf_hub_download(MODEL, name, revision=REVISION) for name in ("vocab.txt", "pytorch_model.bin"))
    words = Path(vocabulary).read_text(encoding="utf-8").split("\n")
    tokenizer = Tokenizer(models.WordPiece({word: i for i, word in enumerate(words) if word}, unk_token="[UNK]"))
    tokenizer.add_special_tokens(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"])
    tokenizer.normalizer = normalizers.BertNormalizer(lowercase=True)
    tokenizer.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    marks = [(mark, tokenizer.token_to_id(mark)) for mark in ("[CLS]", "[SEP]")]
    tokenizer.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=marks)
    tokenizer.enable_truncation(512)
    weights = torch.load(path, map_location="cpu", weights_only=True)
    # El formato original se lee entero en memoria. Una copia mapeada desde disco libera unos 400 MB.
    copy = Path(path).parent / f"mapped-{os.getpid()}.pt"
    with contextlib.suppress(OSError, RuntimeError):
        torch.save(weights, copy)
        weights = torch.load(copy, map_location="cpu", mmap=True, weights_only=True)
    with contextlib.suppress(OSError):
        copy.unlink(missing_ok=True)  # el mapa sigue siendo válido después de borrar el archivo

    def linear(x, name):
        return F.linear(x, weights[name + ".weight"], weights[name + ".bias"])

    def norm(x, name):
        return F.layer_norm(x, (WIDTH,), weights[name + ".weight"], weights[name + ".bias"], 1e-12)

    def score(text):
        ids = torch.tensor([tokenizer.encode(text).ids])
        base = "bert.embeddings."
        x = F.embedding(ids, weights[base + "word_embeddings.weight"])
        x = x + weights[base + "position_embeddings.weight"][:ids.shape[1]]
        x = norm(x + weights[base + "token_type_embeddings.weight"][0], base + "LayerNorm")
        for i in range(LAYERS):
            layer = f"bert.encoder.layer.{i}."
            query, key, value = (linear(x, f"{layer}attention.self.{n}").view(1, -1, HEADS, WIDTH // HEADS)
                                 .transpose(1, 2) for n in ("query", "key", "value"))
            attended = F.scaled_dot_product_attention(query, key, value).transpose(1, 2).reshape(1, -1, WIDTH)
            x = norm(x + linear(attended, layer + "attention.output.dense"), layer + "attention.output.LayerNorm")
            hidden = F.gelu(linear(x, layer + "intermediate.dense"))
            x = norm(x + linear(hidden, layer + "output.dense"), layer + "output.LayerNorm")
        pooled = torch.tanh(linear(x[:, 0], "bert.pooler.dense"))
        return linear(pooled, "classifier").softmax(-1)[0].tolist()

    def predict(texts):
        with torch.inference_mode():
            return [score(text) for text in texts]

    return predict
