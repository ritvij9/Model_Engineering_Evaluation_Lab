"""Committed results must be internally consistent, and the docs must quote them correctly.

These tests need no dataset: they recompute every headline metric from the
committed per-example prediction files. They guard against the V1 failure mode of
documents drifting away from the artifacts they describe.
"""

import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import accuracy_score, f1_score

from banking77.report import headline_rows
from tests.conftest import REPO_ROOT

REPORTS = REPO_ROOT / "reports"
V2 = REPORTS / "v2"


def _metrics(path):
    df = pd.read_csv(path, keep_default_na=False)
    return (
        accuracy_score(df["true_label"], df["predicted_label"]),
        f1_score(df["true_label"], df["predicted_label"], average="macro"),
        df,
    )


# ----------------------------------------------------------------------------- V1 (frozen)
def test_v1_official_test_summary_matches_predictions():
    summary = json.loads((REPORTS / "official_test_summary.json").read_text(encoding="utf-8"))
    files = {
        "word_char_tfidf": "word_char_tfidf_test_predictions.csv",
        "minilm_embeddings_logreg_C10": "minilm_embeddings_logreg_C10_test_predictions.csv",
    }
    for record in summary["metrics"]:
        acc, f1, df = _metrics(REPORTS / files[record["model"]])
        assert len(df) == record["test_examples"] == 3080
        assert acc == pytest.approx(record["accuracy"], abs=1e-12)
        assert f1 == pytest.approx(record["macro_f1"], abs=1e-12)


@pytest.mark.parametrize(
    ("metrics_file", "predictions_file"),
    [
        ("baseline_metrics.json", "baseline_validation_predictions.csv"),
        ("char_tfidf_metrics.json", "char_tfidf_validation_predictions.csv"),
        ("minilm_metrics.json", "minilm_validation_predictions.csv"),
    ],
)
def test_v1_validation_metrics_match_predictions(metrics_file, predictions_file):
    record = json.loads((REPORTS / metrics_file).read_text(encoding="utf-8"))
    acc, f1, _ = _metrics(REPORTS / predictions_file)
    assert acc == pytest.approx(record["accuracy"], abs=1e-12)
    assert f1 == pytest.approx(record["macro_f1"], abs=1e-12)


# ----------------------------------------------------------------------------- V2
needs_v2 = pytest.mark.skipif(
    not (V2 / "cv" / "selection.json").is_file(), reason="V2 results not generated yet"
)


@needs_v2
def test_v2_selection_matches_cv_summary(repo_config):
    selection = json.loads((V2 / "cv" / "selection.json").read_text(encoding="utf-8"))
    summary = pd.read_csv(V2 / "cv" / "summary.csv")
    folds = pd.read_csv(V2 / "cv" / "fold_results.csv")
    assert selection["C_grid"] == list(repo_config.tuning.C_grid)
    assert set(folds["family"]) == set(repo_config.families)
    # Equal treatment: every family evaluated on every C for every fold.
    counts = folds.groupby("family").size()
    assert (counts == len(repo_config.tuning.C_grid) * repo_config.cv.n_splits).all()
    assert folds.groupby("family")["fold"].nunique().eq(repo_config.cv.n_splits).all()
    for family, chosen in selection["families"].items():
        rows = summary[summary["family"] == family]
        best = rows.loc[rows["mean_macro_f1"].idxmax()]
        assert chosen["C"] == best["C"]
        means = folds[(folds["family"] == family) & np.isclose(folds["C"], chosen["C"])]
        assert means["macro_f1"].mean() == pytest.approx(chosen["cv_mean_macro_f1"])
    best_family = max(
        selection["families"], key=lambda f: selection["families"][f]["cv_mean_macro_f1"]
    )
    assert selection["champion"] == best_family


@needs_v2
def test_v2_oof_predictions_match_selection():
    selection = json.loads((V2 / "cv" / "selection.json").read_text(encoding="utf-8"))
    for family, chosen in selection["families"].items():
        acc, f1, df = _metrics(V2 / "cv" / f"oof_predictions_{family}.csv")
        assert len(df) == 10003
        assert acc == pytest.approx(chosen["oof_pooled"]["accuracy"], abs=1e-12)
        assert f1 == pytest.approx(chosen["oof_pooled"]["macro_f1"], abs=1e-12)


@needs_v2
def test_v2_test_summary_matches_predictions():
    summary = json.loads((V2 / "test" / "summary.json").read_text(encoding="utf-8"))
    assert summary["used_for_selection"] is False
    for family, m in summary["models"].items():
        acc, f1, df = _metrics(V2 / "test" / f"predictions_{family}.csv")
        assert len(df) == 3080
        assert acc == pytest.approx(m["accuracy"], abs=1e-12)
        assert f1 == pytest.approx(m["macro_f1"], abs=1e-12)


@needs_v2
def test_results_md_and_readme_quote_generated_numbers(repo_config):
    results = (V2 / "RESULTS.md").read_text(encoding="utf-8")
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for row in headline_rows(repo_config):
        line = "| " + " | ".join(row.values()) + " |"
        assert line in results, f"RESULTS.md is stale: {line}"
        assert line in readme, f"README headline table is stale: {line}"
