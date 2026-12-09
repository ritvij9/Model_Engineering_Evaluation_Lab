"""Load the real trained bundles (if present) and check them against committed results.

Skipped when ``models/v2`` has not been built (e.g. in CI). Run ``banking77 train``
first. MiniLM loads its encoder from the bundle, so no network is needed.
"""

import json

import pandas as pd
import pytest

from banking77.data import canonical_labels
from banking77.inference import IntentClassifier
from tests.conftest import REPO_ROOT

MODELS = REPO_ROOT / "models" / "v2"
TEST_PREDICTIONS = REPO_ROOT / "reports" / "v2" / "test"
FAMILIES = ["tfidf_word", "tfidf_word_char", "minilm"]

pytestmark = pytest.mark.skipif(not MODELS.is_dir(), reason="models/v2 not built")


@pytest.fixture(scope="module", params=FAMILIES)
def loaded(request):
    family = request.param
    if not (MODELS / family).is_dir():
        pytest.skip(f"bundle {family} missing")
    return family, IntentClassifier.load(MODELS / family)


def test_bundle_metadata(loaded):
    family, clf = loaded
    models = json.loads((REPO_ROOT / "reports" / "v2" / "models.json").read_text("utf-8"))
    assert clf.metadata["family"] == family
    assert clf.metadata["C"] == models["models"][family]["C"]
    assert clf.threshold == pytest.approx(models["models"][family]["escalation"]["threshold"])
    assert sorted(clf.labels) == sorted(canonical_labels())
    assert clf.metadata["training_data"]["rows"] == 10003


def test_bundle_reproduces_committed_test_predictions(loaded):
    family, clf = loaded
    committed = pd.read_csv(TEST_PREDICTIONS / f"predictions_{family}.csv", keep_default_na=False)
    sample = committed.sample(n=200, random_state=0)
    predictions = clf.predict(sample["text"].tolist(), top_k=3)
    agree = sum(p.intent == e for p, e in zip(predictions, sample["predicted_label"], strict=True))
    assert agree == len(sample)
    for p, conf in zip(predictions, sample["confidence"], strict=True):
        assert p.confidence == pytest.approx(conf, abs=1e-6)
