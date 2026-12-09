"""Shared fixtures: a synthetic BANKING77-shaped dataset and a fake sentence encoder.

The synthetic data uses the real 77 labels (including ``Refund_not_showing_up`` and
``reverted_card_payment?``) so label-preservation is exercised end to end, while
staying small enough for the whole suite to run in well under a minute offline.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from banking77.config import load_config
from banking77.data import canonical_labels, sha256_file
from banking77.embeddings import SentenceEmbedder

REPO_ROOT = Path(__file__).resolve().parents[1]
FILLER = ["please", "help", "my", "account", "today", "issue", "thanks", "question", "bank", "app"]


def synthetic_frame(n_per_label: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for label in canonical_labels():
        words = [w for w in label.lower().replace("?", "").split("_") if w]
        for i in range(n_per_label):
            picked = list(rng.choice(words, size=min(2, len(words)), replace=False))
            noise = list(rng.choice(FILLER, size=3))
            tokens = picked + noise
            rng.shuffle(tokens)
            rows.append({"text": " ".join(tokens) + f" {i}", "category": label})
    return pd.DataFrame(rows).sample(frac=1.0, random_state=seed).reset_index(drop=True)


class FakeSentenceModel:
    """Deterministic stand-in for SentenceTransformer: hashed bag of words, L2-normalized."""

    dim = 128

    def encode(self, texts, batch_size=32, show_progress_bar=False, convert_to_numpy=True):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for token in text.lower().split():
                h = int(hashlib.md5(token.encode()).hexdigest(), 16)
                out[i, h % self.dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.where(norms == 0, 1, norms)

    def save(self, directory: str) -> None:
        Path(directory).mkdir(parents=True, exist_ok=True)
        (Path(directory) / "fake_encoder.txt").write_text("fake", encoding="utf-8")


@pytest.fixture
def fake_encoder(monkeypatch):
    """Replace the real MiniLM loader so embedding code paths run offline."""
    loads = []

    def _load(self):
        loads.append(self.local_path)
        self._model = FakeSentenceModel()
        return self._model

    monkeypatch.setattr(SentenceEmbedder, "_load", _load)
    return loads


def write_project(
    tmp_path: Path, n_train: int = 8, n_test: int = 4, embedding: bool = True
) -> Path:
    """Create a self-contained project (data + config) and return the config path."""
    data = tmp_path / "data"
    data.mkdir()
    train = synthetic_frame(n_train, seed=1)
    test = synthetic_frame(n_test, seed=2)
    train.to_csv(data / "train.csv", index=False)
    test.to_csv(data / "test.csv", index=False)
    embedding_section = (
        """
[families.fake_minilm]
kind = "embedding"
model_id = "fake/encoder"
revision = "0000000"
batch_size = 16
"""
        if embedding
        else ""
    )
    config = f"""
seed = 42

[paths]
root = "."
reports_dir = "reports"
models_dir = "models"
cache_dir = "cache"
v1_test_summary = "missing_v1.json"

[data]
train_path = "data/train.csv"
test_path = "data/test.csv"
text_column = "text"
label_column = "category"
train_url = "file://unused"
test_url = "file://unused"
train_sha256 = "{sha256_file(data / "train.csv")}"
test_sha256 = "{sha256_file(data / "test.csv")}"
train_rows = {len(train)}
test_rows = {len(test)}

[cv]
n_splits = 3
seed = 42
selection_metric = "macro_f1"
n_jobs = 1

[tuning]
C_grid = [1.0, 10.0]
max_iter = 2000

[families.tfidf_word]
kind = "tfidf"
word_ngram_range = [1, 2]
word_min_df = 1

[families.tfidf_word_char]
kind = "tfidf"
word_ngram_range = [1, 2]
word_min_df = 1
char_analyzer = "char_wb"
char_ngram_range = [3, 4]
char_min_df = 1
char_max_features = 5000
{embedding_section}
[inference]
top_k = 3
escalation_target_accuracy = 0.9

[evaluation]
bootstrap_samples = 50
bootstrap_seed = 0
calibration_bins = 10
coverage_thresholds = [0.0, 0.5, 0.9]
error_examples_per_pair = 2

[benchmark]
single_message_runs = 5
warmup_runs = 1
batch_sizes = [4]
batch_repeats = 2
seed = 0
"""
    path = tmp_path / "config.toml"
    path.write_text(config, encoding="utf-8")
    return path


@pytest.fixture
def project(tmp_path):
    """Config for a synthetic project with two TF-IDF families and a fake embedding family."""
    return load_config(write_project(tmp_path))


@pytest.fixture
def tfidf_project(tmp_path):
    return load_config(write_project(tmp_path, embedding=False))


@pytest.fixture(scope="session")
def repo_config():
    return load_config(REPO_ROOT / "configs" / "v2.toml")
