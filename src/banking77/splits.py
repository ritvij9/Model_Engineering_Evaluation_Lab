"""Deterministic stratified cross-validation folds shared by every model family."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np
from sklearn.model_selection import StratifiedKFold

Fold = tuple[np.ndarray, np.ndarray]


def make_folds(labels: Sequence[str], n_splits: int, seed: int) -> list[Fold]:
    """Stratified, shuffled K-fold indices. Same labels + seed => identical folds."""
    y = np.asarray(labels)
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = [(tr.astype(np.int64), va.astype(np.int64)) for tr, va in splitter.split(y, y)]
    assert_valid_folds(folds, len(y))
    return folds


def assert_valid_folds(folds: Sequence[Fold], n_samples: int) -> None:
    """Every row is validated exactly once and never appears in its own training fold."""
    seen = np.zeros(n_samples, dtype=np.int64)
    for train_idx, val_idx in folds:
        if np.intersect1d(train_idx, val_idx).size:
            raise AssertionError("A fold's training and validation indices overlap")
        if train_idx.size + val_idx.size != n_samples:
            raise AssertionError("A fold does not partition the dataset")
        seen[val_idx] += 1
    if not np.all(seen == 1):
        raise AssertionError("Validation folds do not cover every row exactly once")


def folds_fingerprint(folds: Sequence[Fold]) -> str:
    """SHA-256 over the validation indices: proves two runs used identical folds."""
    digest = hashlib.sha256()
    for _, val_idx in folds:
        digest.update(np.sort(val_idx).astype("<i8").tobytes())
        digest.update(b"|")
    return digest.hexdigest()
