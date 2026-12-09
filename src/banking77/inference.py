"""Production-style inference: intent, confidence, top-k and confidence-based escalation.

Example::

    from banking77 import IntentClassifier

    clf = IntentClassifier.load("models/v2/minilm")
    result = clf.predict_one("My card still hasn't arrived")
    result.intent, result.confidence, result.top_k, result.escalate

``confidence`` is the classifier's highest predicted class probability.
``escalate`` is True when ``confidence < threshold``; the caller should then send
the message to a human instead of routing it automatically. The default threshold
is stored in the bundle (chosen on out-of-fold *training* predictions) and can be
overridden per classifier or per call.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.pipeline import Pipeline

from banking77.artifacts import load_bundle


@dataclass(frozen=True)
class IntentPrediction:
    text: str
    intent: str
    confidence: float
    top_k: tuple[tuple[str, float], ...]
    escalate: bool
    threshold: float

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["top_k"] = [{"intent": i, "probability": p} for i, p in self.top_k]
        return payload


def _check_threshold(value: float) -> float:
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"threshold must be within [0, 1], got {value}")
    return value


class IntentClassifier:
    def __init__(
        self,
        pipeline: Pipeline,
        metadata: dict[str, Any],
        threshold: float | None = None,
        top_k: int | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.metadata = metadata
        self.labels: tuple[str, ...] = tuple(
            str(c) for c in pipeline.named_steps["classifier"].classes_
        )
        default_threshold = metadata.get("escalation", {}).get("threshold", 0.0)
        self.threshold = _check_threshold(default_threshold if threshold is None else threshold)
        self.top_k = self._check_top_k(top_k if top_k is not None else metadata.get("top_k", 3))

    @classmethod
    def load(
        cls,
        directory: str | Path,
        threshold: float | None = None,
        top_k: int | None = None,
        verify: bool = True,
    ) -> IntentClassifier:
        pipeline, metadata = load_bundle(Path(directory), verify=verify)
        return cls(pipeline, metadata, threshold=threshold, top_k=top_k)

    def _check_top_k(self, k: int) -> int:
        k = int(k)
        if not 1 <= k <= len(self.labels):
            raise ValueError(f"top_k must be within [1, {len(self.labels)}], got {k}")
        return k

    @staticmethod
    def _check_texts(texts: str | Sequence[str]) -> list[str]:
        if isinstance(texts, str):
            texts = [texts]
        out = list(texts)
        for i, text in enumerate(out):
            if not isinstance(text, str):
                raise TypeError(f"texts[{i}] must be str, got {type(text).__name__}")
            if not text.strip():
                raise ValueError(f"texts[{i}] is empty or whitespace-only")
        return out

    def predict_proba(self, texts: str | Sequence[str]) -> np.ndarray:
        items = self._check_texts(texts)
        if not items:
            return np.empty((0, len(self.labels)))
        return self.pipeline.predict_proba(items)

    def predict(
        self,
        texts: str | Sequence[str],
        top_k: int | None = None,
        threshold: float | None = None,
    ) -> list[IntentPrediction]:
        items = self._check_texts(texts)
        k = self.top_k if top_k is None else self._check_top_k(top_k)
        t = self.threshold if threshold is None else _check_threshold(threshold)
        if not items:
            return []
        proba = self.pipeline.predict_proba(items)
        order = np.argsort(-proba, axis=1, kind="stable")[:, :k]
        results = []
        for text, row, idx in zip(items, proba, order, strict=True):
            top = tuple((self.labels[j], float(row[j])) for j in idx)
            confidence = top[0][1]
            results.append(
                IntentPrediction(
                    text=text,
                    intent=top[0][0],
                    confidence=confidence,
                    top_k=top,
                    escalate=confidence < t,
                    threshold=t,
                )
            )
        return results

    def predict_one(
        self, text: str, top_k: int | None = None, threshold: float | None = None
    ) -> IntentPrediction:
        return self.predict([text], top_k=top_k, threshold=threshold)[0]
