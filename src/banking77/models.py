"""Model factory: one place that turns a family config into a scikit-learn Pipeline."""

from __future__ import annotations

from sklearn.base import TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from banking77.config import FamilyConfig
from banking77.embeddings import SentenceEmbedder


def build_features(family: FamilyConfig, cache_dir: str | None = None) -> TransformerMixin:
    p = family.params
    if family.kind == "tfidf":
        word = TfidfVectorizer(
            ngram_range=tuple(p.get("word_ngram_range", (1, 2))),
            min_df=p.get("word_min_df", 2),
        )
        if "char_ngram_range" not in p:
            return word
        char = TfidfVectorizer(
            analyzer=p.get("char_analyzer", "char_wb"),
            ngram_range=tuple(p["char_ngram_range"]),
            min_df=p.get("char_min_df", 2),
            max_features=p.get("char_max_features"),
        )
        return FeatureUnion([("word", word), ("char", char)])
    if family.kind == "embedding":
        return SentenceEmbedder(
            model_id=p["model_id"],
            revision=p["revision"],
            batch_size=int(p.get("batch_size", 32)),
            cache_dir=cache_dir,
        )
    raise ValueError(f"Unknown family kind: {family.kind}")


def build_classifier(C: float, max_iter: int, seed: int) -> LogisticRegression:
    """Multinomial logistic regression (lbfgs). Identical for every family."""
    return LogisticRegression(C=C, max_iter=max_iter, random_state=seed)


def build_pipeline(
    family: FamilyConfig, C: float, max_iter: int, seed: int, cache_dir: str | None = None
) -> Pipeline:
    return Pipeline(
        [
            ("features", build_features(family, cache_dir=cache_dir)),
            ("classifier", build_classifier(C, max_iter, seed)),
        ]
    )
