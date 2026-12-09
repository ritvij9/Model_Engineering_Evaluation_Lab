"""Prediction contract, artifact save/load and integrity checks."""

import json

import numpy as np
import pytest

from banking77.artifacts import (
    MANIFEST_FILE,
    METADATA_FILE,
    ArtifactIntegrityError,
    load_bundle,
    save_bundle,
    verify_bundle,
)
from banking77.data import canonical_labels, load_test, load_train
from banking77.embeddings import SentenceEmbedder
from banking77.inference import IntentClassifier, IntentPrediction
from banking77.models import build_pipeline


def _bundle(config, family, tmp_path, threshold=0.5):
    train = load_train(config)
    pipe = build_pipeline(config.families[family], 10.0, 2000, 42)
    pipe.fit(train.texts, train.labels)
    meta = {
        "family": family,
        "C": 10.0,
        "top_k": 3,
        "escalation": {"threshold": threshold, "target_accuracy": 0.9},
    }
    return save_bundle(pipe, tmp_path / "bundle" / family, meta), pipe


@pytest.fixture
def bundle(tfidf_project, tmp_path):
    path, _ = _bundle(tfidf_project, "tfidf_word_char", tmp_path)
    return path


@pytest.fixture
def clf(bundle):
    return IntentClassifier.load(bundle)


def test_prediction_contract(clf, tfidf_project):
    texts = load_test(tfidf_project).texts[:25]
    results = clf.predict(texts, top_k=5)
    assert len(results) == 25
    for text, r in zip(texts, results, strict=True):
        assert isinstance(r, IntentPrediction)
        assert r.text == text
        assert r.intent in clf.labels
        assert len(r.top_k) == 5
        probs = [p for _, p in r.top_k]
        assert probs == sorted(probs, reverse=True)
        assert all(0.0 <= p <= 1.0 for p in probs)
        assert r.top_k[0] == (r.intent, r.confidence)
        assert len({label for label, _ in r.top_k}) == 5
        assert r.escalate == (r.confidence < r.threshold)
        payload = r.to_dict()
        assert set(payload) == {"text", "intent", "confidence", "top_k", "escalate", "threshold"}
        json.dumps(payload)  # serialisable for an API response


def test_labels_preserved_exactly(clf):
    assert sorted(clf.labels) == sorted(canonical_labels())
    assert "Refund_not_showing_up" in clf.labels and "reverted_card_payment?" in clf.labels


def test_probabilities_match_pipeline(clf, tfidf_project):
    texts = load_test(tfidf_project).texts[:10]
    proba = clf.predict_proba(texts)
    np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-9)
    for r, row in zip(clf.predict(texts), proba, strict=True):
        assert r.confidence == pytest.approx(row.max())
        assert r.intent == clf.labels[int(np.argmax(row))]


def test_escalation_threshold_is_configurable(bundle, tfidf_project):
    text = load_test(tfidf_project).texts[0]
    stored = IntentClassifier.load(bundle)
    assert stored.threshold == 0.5
    assert IntentClassifier.load(bundle, threshold=0.0).predict_one(text).escalate is False
    assert IntentClassifier.load(bundle, threshold=1.0).predict_one(text).escalate is True
    assert stored.predict_one(text, threshold=1.0).escalate is True  # per-call override
    assert stored.predict_one(text, threshold=0.0).escalate is False
    assert stored.threshold == 0.5


@pytest.mark.parametrize("bad", [-0.1, 1.1])
def test_invalid_threshold_rejected(clf, bad):
    with pytest.raises(ValueError, match="threshold"):
        clf.predict("card arrival", threshold=bad)


@pytest.mark.parametrize("k", [0, 78])
def test_invalid_top_k_rejected(clf, k):
    with pytest.raises(ValueError, match="top_k"):
        clf.predict("card arrival", top_k=k)


def test_input_validation(clf):
    assert clf.predict([]) == []
    assert len(clf.predict("a single string is accepted")) == 1
    with pytest.raises(ValueError, match="empty"):
        clf.predict(["fine", "   "])
    with pytest.raises(TypeError):
        clf.predict(["fine", 3])  # type: ignore[list-item]


def test_save_load_roundtrip_is_identical(tfidf_project, tmp_path):
    path, pipe = _bundle(tfidf_project, "tfidf_word", tmp_path)
    loaded, meta = load_bundle(path)
    texts = load_test(tfidf_project).texts
    np.testing.assert_array_equal(pipe.predict_proba(texts), loaded.predict_proba(texts))
    assert meta["classes"] == list(pipe.named_steps["classifier"].classes_)
    assert meta["schema_version"] == 1
    assert set(verify_bundle(path)) == {"model.joblib", "metadata.json"}


def test_tampered_model_rejected(bundle):
    # Never load a corrupted pickle: verification must stop it before joblib does.
    with (bundle / "model.joblib").open("ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(ArtifactIntegrityError, match=r"Checksum mismatch for model\.joblib"):
        IntentClassifier.load(bundle)


def test_verification_opt_out(bundle):
    meta_path = bundle / METADATA_FILE
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["note"] = "edited after creation"
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError, match=r"metadata\.json"):
        IntentClassifier.load(bundle)
    assert IntentClassifier.load(bundle, verify=False).metadata["note"] == "edited after creation"


def test_missing_and_extra_files_rejected(bundle):
    (bundle / "unexpected.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError, match="extra"):
        verify_bundle(bundle)
    (bundle / "unexpected.txt").unlink()
    (bundle / MANIFEST_FILE).unlink()
    with pytest.raises(ArtifactIntegrityError, match="MANIFEST"):
        verify_bundle(bundle)


def test_metadata_label_mismatch_rejected(bundle):
    meta_path = bundle / METADATA_FILE
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["classes"] = sorted(meta["classes"], reverse=True)
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError, match="labels differ"):
        load_bundle(bundle, verify=False)
    meta["classes"] = sorted(meta["classes"])
    meta["schema_version"] = 99
    meta_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ArtifactIntegrityError, match="schema"):
        load_bundle(bundle, verify=False)


def test_missing_bundle_directory(tmp_path):
    with pytest.raises(FileNotFoundError):
        IntentClassifier.load(tmp_path / "nothing")


def test_embedding_bundle_is_self_contained(project, tmp_path, fake_encoder):
    path, pipe = _bundle(project, "fake_minilm", tmp_path)
    assert (path / "encoder" / "fake_encoder.txt").is_file()
    assert "encoder/fake_encoder.txt" in verify_bundle(path)
    loaded = IntentClassifier.load(path)
    features = loaded.pipeline.named_steps["features"]
    assert isinstance(features, SentenceEmbedder)
    assert features.local_path == str(path / "encoder")
    assert features.cache_dir is None
    assert fake_encoder[-1] == str(path / "encoder")  # eagerly loaded from the bundle copy
    texts = load_test(project).texts[:20]
    np.testing.assert_allclose(pipe.predict_proba(texts), loaded.predict_proba(texts))
    assert loaded.metadata["encoder_dir"] == "encoder"
