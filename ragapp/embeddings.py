"""
Embeddings with a switchable provider.

- 'local'  : HashingVectorizer. Deterministic, offline, no key. Matches words, not meaning,
             so it is meant for tests and demos.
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


def get_embedder(config):
    if config.embed_provider == "openai":
        if not config.openai_api_key:
            raise RuntimeError("EMBED_PROVIDER=openai but OPENAI_API_KEY is not set.")
        return OpenAIEmbedder(config.openai_api_key)
    return LocalEmbedder()
