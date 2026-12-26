"""
Embeddings with a switchable provider.

- 'local'  : HashingVectorizer. Deterministic, offline, no key. Matches words, not meaning,
             so it is meant for tests and demos.
- 'e5'     : multilingual-e5-small through onnxruntime. Free, offline after the first download
             (about 470 MB), understands Russian and English.
- 'openai' : text-embedding-3-small (needs OPENAI_API_KEY).

Both return a list of fixed-size float vectors.
"""
from __future__ import annotations

from typing import List


class LocalEmbedder:
    """Offline embeddings: hashing trick + L2 normalization, fixed dimension."""

    def __init__(self, n_features: int = 512):
        from sklearn.feature_extraction.text import HashingVectorizer

        self.dim = n_features
        self._vec = HashingVectorizer(
            n_features=n_features, alternate_sign=False, norm="l2"
        )

    def embed(self, texts: List[str]) -> List[List[float]]:
        X = self._vec.transform(texts).toarray().astype(float)
        return X.tolist()


class OpenAIEmbedder:
    """Embeddings through the OpenAI API."""

    def __init__(self, api_key: str, model: str = "text-embedding-3-small"):
        from openai import OpenAI

        self._client = OpenAI(api_key=api_key)
        self.model = model
        self.dim = 1536

    def embed(self, texts: List[str]) -> List[List[float]]:
        resp = self._client.embeddings.create(model=self.model, input=texts)
        return [d.embedding for d in resp.data]


class E5Embedder:
    """Local neural embeddings: intfloat/multilingual-e5-small (MIT) in ONNX, no torch needed.

    E5 was trained with the prefixes "query: " and "passage: ", so questions and document
    chunks are encoded differently. Texts are cut at 512 tokens, the limit of the model.
    """

    REPO = "intfloat/multilingual-e5-small"
    REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"  # pinned so results are repeatable

    def __init__(self, batch_size: int = 1):
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        def fetch(name: str) -> str:
            return hf_hub_download(self.REPO, name, revision=self.REVISION)

        self.dim = 384
        self.batch_size = batch_size
        self._tok = Tokenizer.from_file(fetch("tokenizer.json"))
        self._tok.enable_truncation(512)
        self._tok.enable_padding(pad_id=1, pad_token="<pad>")
        # One text at a time and no memory arena: on a CPU a batch is not faster, and the arena
        # keeps the buffers of the largest batch forever. The vectors are the same.
        options = ort.SessionOptions()
        options.enable_cpu_mem_arena = False
        self._session = ort.InferenceSession(
            fetch("onnx/model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        self._inputs = {i.name for i in self._session.get_inputs()}

    def embed(self, texts: List[str]) -> List[List[float]]:
        """Embed document chunks."""
        return self._encode([f"passage: {t}" for t in texts])

    def embed_query(self, text: str) -> List[float]:
        """Embed one question."""
        return self._encode([f"query: {text}"])[0]

    def _encode(self, texts: List[str]) -> List[List[float]]:
        import numpy as np

        out = []
        for i in range(0, len(texts), self.batch_size):
            enc = self._tok.encode_batch(texts[i : i + self.batch_size])
            ids = np.array([e.ids for e in enc], dtype=np.int64)
            mask = np.array([e.attention_mask for e in enc], dtype=np.int64)
            feed = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
            hidden = self._session.run(None, {k: v for k, v in feed.items() if k in self._inputs})[0]
            # mean over real tokens, then L2 normalization, as the model card prescribes
            pooled = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
            out.extend((pooled / np.linalg.norm(pooled, axis=1, keepdims=True)).tolist())
        return out


def get_embedder(config):
    if config.embed_provider == "e5":
        return E5Embedder()
    if config.embed_provider == "openai":
        if not config.openai_api_key:
            raise RuntimeError("EMBED_PROVIDER=openai but OPENAI_API_KEY is not set.")
        return OpenAIEmbedder(config.openai_api_key)
    return LocalEmbedder()
