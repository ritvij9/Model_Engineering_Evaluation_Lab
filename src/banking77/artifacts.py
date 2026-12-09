"""Self-contained model bundles with an integrity manifest.

Layout of a bundle directory::

    model.joblib     fitted scikit-learn Pipeline (features + logistic regression)
    metadata.json    labels, hyperparameters, data checksums, versions, escalation policy
    encoder/         saved Sentence-Transformers encoder (embedding models only)
    MANIFEST.json    SHA-256 of every file above

Security: ``model.joblib`` is a pickle. Only load bundles you produced or trust;
the manifest detects accidental corruption or tampering *after* creation, not a
malicious bundle built from scratch.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import joblib
from sklearn.pipeline import Pipeline

from banking77.data import sha256_file
from banking77.embeddings import SentenceEmbedder
from banking77.reporting import read_json, write_json

BUNDLE_SCHEMA_VERSION = 1
MODEL_FILE = "model.joblib"
METADATA_FILE = "metadata.json"
MANIFEST_FILE = "MANIFEST.json"
ENCODER_DIR = "encoder"


class ArtifactIntegrityError(RuntimeError):
    """Raised when a bundle is missing files or its contents do not match the manifest."""


def _bundle_files(directory: Path) -> list[Path]:
    return sorted(p for p in directory.rglob("*") if p.is_file() and p.name != MANIFEST_FILE)


def save_bundle(pipeline: Pipeline, directory: Path, metadata: dict[str, Any]) -> Path:
    directory = Path(directory)
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    features = pipeline.named_steps["features"]
    meta = dict(metadata)
    meta["schema_version"] = BUNDLE_SCHEMA_VERSION
    meta["classes"] = [str(c) for c in pipeline.named_steps["classifier"].classes_]
    if isinstance(features, SentenceEmbedder):
        features.save_encoder(directory / ENCODER_DIR)
        # Bundles never depend on the experiment cache or the network.
        features.cache_dir = None
        features.local_path = None
        meta["encoder_dir"] = ENCODER_DIR
    joblib.dump(pipeline, directory / MODEL_FILE, compress=3)
    write_json(directory / METADATA_FILE, meta)
    manifest = {
        p.relative_to(directory).as_posix(): sha256_file(p) for p in _bundle_files(directory)
    }
    write_json(directory / MANIFEST_FILE, {"algorithm": "sha256", "files": manifest})
    return directory


def verify_bundle(directory: Path) -> dict[str, str]:
    directory = Path(directory)
    manifest_path = directory / MANIFEST_FILE
    if not manifest_path.is_file():
        raise ArtifactIntegrityError(f"No {MANIFEST_FILE} in {directory}")
    expected = read_json(manifest_path)["files"]
    actual_files = {p.relative_to(directory).as_posix() for p in _bundle_files(directory)}
    missing = sorted(set(expected) - actual_files)
    extra = sorted(actual_files - set(expected))
    if missing or extra:
        raise ArtifactIntegrityError(f"Bundle file set changed: missing={missing}, extra={extra}")
    for rel, digest in expected.items():
        if sha256_file(directory / rel) != digest:
            raise ArtifactIntegrityError(f"Checksum mismatch for {rel} in {directory}")
    return expected


def load_bundle(directory: Path, verify: bool = True) -> tuple[Pipeline, dict[str, Any]]:
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(f"Model bundle not found: {directory}")
    if verify:
        verify_bundle(directory)
    metadata = read_json(directory / METADATA_FILE)
    if metadata.get("schema_version") != BUNDLE_SCHEMA_VERSION:
        raise ArtifactIntegrityError(
            f"Unsupported bundle schema {metadata.get('schema_version')}; "
            f"expected {BUNDLE_SCHEMA_VERSION}"
        )
    pipeline = joblib.load(directory / MODEL_FILE)
    classes = [str(c) for c in pipeline.named_steps["classifier"].classes_]
    if classes != metadata["classes"]:
        raise ArtifactIntegrityError("Classifier labels differ from metadata.json")
    features = pipeline.named_steps["features"]
    if isinstance(features, SentenceEmbedder):
        encoder_dir = directory / metadata.get("encoder_dir", ENCODER_DIR)
        if not encoder_dir.is_dir():
            raise ArtifactIntegrityError(f"Encoder directory missing: {encoder_dir}")
        features.local_path = str(encoder_dir)
        features.cache_dir = None
        # Load eagerly: a broken encoder fails here, not on the first request,
        # and measured load time includes the encoder.
        features.load_encoder()
    return pipeline, metadata
