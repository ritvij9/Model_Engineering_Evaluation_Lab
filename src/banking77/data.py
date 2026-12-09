"""Dataset download, loading and integrity validation.

Everything downstream consumes a validated ``Dataset``: a text column and a label
column whose labels are the 77 original BANKING77 intents, byte for byte
(including the dataset's own quirks such as ``Refund_not_showing_up`` and
``reverted_card_payment?``).
"""

from __future__ import annotations

import hashlib
import re
import shutil
import tempfile
import urllib.request
from dataclasses import dataclass
from importlib import resources
from pathlib import Path

import pandas as pd

from banking77.config import Config, DataConfig

TEXT = "text"
LABEL = "label"


class DataValidationError(ValueError):
    """Raised when a dataset file fails an integrity or schema check."""


@dataclass(frozen=True)
class Dataset:
    """Validated split with canonical column names ``text`` and ``label``."""

    name: str
    frame: pd.DataFrame
    sha256: str

    @property
    def texts(self) -> list[str]:
        return self.frame[TEXT].tolist()

    @property
    def labels(self) -> list[str]:
        return self.frame[LABEL].tolist()

    def __len__(self) -> int:
        return len(self.frame)


def canonical_labels() -> list[str]:
    """The 77 BANKING77 intent labels exactly as they appear in the dataset."""
    text = resources.files("banking77").joinpath("resources/labels.txt").read_text("utf-8")
    labels = [line for line in text.split("\n") if line]
    if len(labels) != len(set(labels)):
        raise DataValidationError("Packaged label list contains duplicates")
    return labels


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, destination: Path, expected_sha256: str, timeout: int = 60) -> Path:
    """Download to a temp file, verify its checksum, then move it into place atomically."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False, suffix=".part") as tmp:
        tmp_path = Path(tmp.name)
        with urllib.request.urlopen(url, timeout=timeout) as response:
            shutil.copyfileobj(response, tmp)
    actual = sha256_file(tmp_path)
    if actual != expected_sha256:
        tmp_path.unlink(missing_ok=True)
        raise DataValidationError(
            f"Checksum mismatch for {url}: expected {expected_sha256}, got {actual}"
        )
    tmp_path.replace(destination)
    return destination


def download_dataset(config: Config, force: bool = False) -> dict[str, Path]:
    d = config.data
    out = {}
    for split, url, path, sha in (
        ("train", d.train_url, d.train_path, d.train_sha256),
        ("test", d.test_url, d.test_path, d.test_sha256),
    ):
        if path.exists() and not force and sha256_file(path) == sha:
            out[split] = path
            continue
        out[split] = download_file(url, path, sha)
    return out


def validate_frame(
    frame: pd.DataFrame,
    *,
    text_column: str,
    label_column: str,
    expected_rows: int | None,
    labels: list[str],
    name: str,
) -> pd.DataFrame:
    """Check schema and content; return a frame with canonical ``text``/``label`` columns."""
    missing = {text_column, label_column} - set(frame.columns)
    if missing:
        raise DataValidationError(f"{name}: missing columns {sorted(missing)}")
    df = frame[[text_column, label_column]].rename(columns={text_column: TEXT, label_column: LABEL})
    if df.isna().any().any():
        raise DataValidationError(f"{name}: {int(df.isna().sum().sum())} missing values")
    for column in (TEXT, LABEL):
        non_str = (~df[column].map(lambda v: isinstance(v, str))).sum()
        if non_str:
            raise DataValidationError(f"{name}: {non_str} non-string values in '{column}'")
    empty = int((df[TEXT].str.strip() == "").sum())
    if empty:
        raise DataValidationError(f"{name}: {empty} empty or whitespace-only texts")
    if expected_rows is not None and len(df) != expected_rows:
        raise DataValidationError(f"{name}: expected {expected_rows} rows, found {len(df)}")
    unknown = sorted(set(df[LABEL]) - set(labels))
    if unknown:
        raise DataValidationError(f"{name}: labels not in the BANKING77 label set: {unknown[:5]}")
    absent = sorted(set(labels) - set(df[LABEL]))
    if absent:
        raise DataValidationError(f"{name}: {len(absent)} intents have no examples: {absent[:5]}")
    return df.reset_index(drop=True)


def load_split(
    path: Path,
    data_config: DataConfig,
    *,
    expected_sha256: str | None,
    expected_rows: int | None,
    name: str,
) -> Dataset:
    path = Path(path)
    if not path.is_file():
        raise DataValidationError(
            f"{name}: file not found at {path}. Run `banking77 download` (see data/README.md)."
        )
    digest = sha256_file(path)
    if expected_sha256 is not None and digest != expected_sha256:
        raise DataValidationError(
            f"{name}: SHA-256 mismatch for {path} (expected {expected_sha256}, got {digest}). "
            "The file is not the pinned BANKING77 release."
        )
    # keep_default_na=False: a message such as "NA" or "null" must stay text.
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    df = validate_frame(
        frame,
        text_column=data_config.text_column,
        label_column=data_config.label_column,
        expected_rows=expected_rows,
        labels=canonical_labels(),
        name=name,
    )
    return Dataset(name=name, frame=df, sha256=digest)


def load_train(config: Config) -> Dataset:
    d = config.data
    return load_split(
        d.train_path, d, expected_sha256=d.train_sha256, expected_rows=d.train_rows, name="train"
    )


def load_test(config: Config) -> Dataset:
    d = config.data
    return load_split(
        d.test_path, d, expected_sha256=d.test_sha256, expected_rows=d.test_rows, name="test"
    )


def normalize_text(text: str) -> str:
    """Lowercase, drop punctuation and collapse whitespace (for near-duplicate checks only)."""
    text = re.sub(r"\s+", " ", text.lower())
    return re.sub(r"[^a-z0-9 ]", "", text).strip()


def overlap_report(train: Dataset, test: Dataset) -> dict[str, int]:
    """Count exact and normalized text overlap within and across splits."""
    report: dict[str, int] = {}
    for kind, key in (("exact", lambda s: s), ("normalized", normalize_text)):
        tr = train.frame[TEXT].map(key)
        te = test.frame[TEXT].map(key)
        shared = set(tr) & set(te)
        both = pd.concat(
            [
                pd.DataFrame({"k": tr, LABEL: train.frame[LABEL]}),
                pd.DataFrame({"k": te, LABEL: test.frame[LABEL]}),
            ]
        )
        conflicts = int((both.groupby("k")[LABEL].nunique() > 1).sum())
        report[f"{kind}_train_duplicate_rows"] = int(tr.duplicated().sum())
        report[f"{kind}_test_duplicate_rows"] = int(te.duplicated().sum())
        report[f"{kind}_test_rows_seen_in_train"] = int(te.isin(shared).sum())
        report[f"{kind}_texts_with_conflicting_labels"] = conflicts
    return report


def validate_dataset(config: Config) -> dict[str, object]:
    """Run every integrity check; raises on failure, returns a summary on success."""
    train = load_train(config)
    test = load_test(config)
    return {
        "train": {"path": str(config.data.train_path), "rows": len(train), "sha256": train.sha256},
        "test": {"path": str(config.data.test_path), "rows": len(test), "sha256": test.sha256},
        "n_labels": len(canonical_labels()),
        "labels_identical_across_splits": set(train.labels) == set(test.labels),
        "overlap": overlap_report(train, test),
    }
