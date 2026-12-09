"""Frozen sentence-embedding featurizer usable inside a scikit-learn Pipeline.

The encoder is pretrained and *not* fitted on BANKING77, so ``fit`` is a no-op.
That is what makes it valid to encode all training texts once and reuse the
vectors across CV folds: no fold's validation data influences the features.

Embeddings can be cached on disk. The cache key covers the model id, the pinned
revision and the exact texts, so a stale cache can never be silently reused
(a defect of the V1 ``tune_minilm_regularization.py`` script).
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


def embedding_cache_key(model_id: str, revision: str, texts: Sequence[str]) -> str:
    digest = hashlib.sha256()
    digest.update(f"{model_id}\0{revision}\0{len(texts)}\0".encode())
    for text in texts:
        digest.update(text.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


class SentenceEmbedder(TransformerMixin, BaseEstimator):
    """Encode texts with a pinned Sentence-Transformers model.

    Parameters
    ----------
    model_id, revision:
        Hugging Face model id and commit hash. Used when ``local_path`` is unset.
    local_path:
        Directory with a saved copy of the encoder (used by saved model bundles so
        inference never needs the network).
    cache_dir:
        Optional on-disk cache for embeddings (experiments only; unset in bundles).
    """

    def __init__(
        self,
        model_id: str,
        revision: str,
        batch_size: int = 32,
        device: str = "cpu",
        local_path: str | None = None,
        cache_dir: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self.batch_size = batch_size
        self.device = device
        self.local_path = local_path
        self.cache_dir = cache_dir

    # The loaded torch model is never pickled; it is reloaded lazily.
    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state.pop("_model", None)
        return state

    def _load(self) -> Any:
        model = getattr(self, "_model", None)
        if model is None:
            from sentence_transformers import SentenceTransformer

            if self.local_path:
                model = SentenceTransformer(self.local_path, device=self.device)
            else:
                model = SentenceTransformer(
                    self.model_id, revision=self.revision, device=self.device
                )
            self._model = model
        return model

    def load_encoder(self) -> None:
        """Load the encoder now instead of on first use."""
        self._load()

    def fit(self, X: Sequence[str], y: Any = None) -> SentenceEmbedder:
        self.n_features_in_ = 1
        return self

    def _encode(self, texts: list[str]) -> np.ndarray:
        vectors = self._load().encode(
            texts,
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return np.asarray(vectors, dtype=np.float32)

    def transform(self, X: Sequence[str]) -> np.ndarray:
        texts = [str(t) for t in X]
        if not self.cache_dir:
            return self._encode(texts)
        cache = Path(self.cache_dir)
        cache.mkdir(parents=True, exist_ok=True)
        path = cache / f"{embedding_cache_key(self.model_id, self.revision, texts)}.npy"
        if path.exists():
            return np.load(path)
        vectors = self._encode(texts)
        tmp = path.with_suffix(".tmp.npy")
        np.save(tmp, vectors)
        tmp.replace(path)
        return vectors

    def save_encoder(self, directory: Path) -> None:
        self._load().save(str(directory))

    def __sklearn_tags__(self):  # pragma: no cover - sklearn metadata only
        tags = super().__sklearn_tags__()
        tags.input_tags.string = True
        tags.input_tags.two_d_array = False
        tags.requires_fit = False
        return tags
