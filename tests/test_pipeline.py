"""End-to-end stage tests on the synthetic project, including test-set isolation."""

import json

import pandas as pd
import pytest

from banking77 import stages
from banking77.benchmark import run_benchmarks
from banking77.inference import IntentClassifier
from banking77.report import headline_rows, write_report
from banking77.reporting import read_json


def _forbid_test_set(monkeypatch):
    def _refuse(*_args, **_kwargs):
        raise AssertionError("The official test set must not be loaded during selection")

    monkeypatch.setattr(stages, "load_test", _refuse)


def test_full_pipeline(project, fake_encoder, monkeypatch):
    with monkeypatch.context() as m:
        _forbid_test_set(m)  # tuning and training must never touch the test set
        selection = stages.tune(project)
        trained = stages.train_final(project)
    reports = project.paths.reports_dir
    assert selection["champion"] in project.families
    assert set(selection["families"]) == set(project.families)
    assert set(trained) == set(project.families)
    for name, info in selection["families"].items():
        assert info["C"] in project.tuning.C_grid
        oof = pd.read_csv(reports / "cv" / f"oof_predictions_{name}.csv", keep_default_na=False)
        assert len(oof) == selection["protocol"]["train_rows"]
        assert set(oof["fold"]) == set(range(project.cv.n_splits))

    summary = stages.evaluate_test(project)
    assert summary["used_for_selection"] is False
    assert "secondary" in summary["test_set_status"]
    assert summary["champion_selected_by_cv"] == selection["champion"]
    assert len(summary["champion_vs_others"]) == len(project.families) - 1
    for m in summary["models"].values():
        lo, hi = m["accuracy_ci95"]
        assert lo <= m["accuracy"] <= hi

    analysis = stages.analyze(project)
    assert set(analysis["families"]) == set(project.families)
    assert analysis["v1_correction"]["C"] == 10.0
    assert (reports / "analysis" / "v1_correction" / "minilm_C10_v1_holdout_errors.csv").is_file()

    path = write_report(project)
    text = path.read_text(encoding="utf-8")
    assert "Test-set disclosure" in text
    assert f"**{selection['champion']}**" in text
    assert [r["Model"] for r in headline_rows(project)] == selection["family_ranking"]

    # Every bundle loads, verifies and serves predictions with its stored threshold.
    for name in project.families:
        clf = IntentClassifier.load(project.paths.models_dir / name)
        assert clf.metadata["escalation"]["source"].startswith("out-of-fold")
        assert clf.metadata["is_champion"] == (name == selection["champion"])
        assert clf.predict_one("card arrival help").intent in clf.labels


def test_pipeline_is_reproducible(tfidf_project, tmp_path):
    runs = []
    for i in range(2):
        cfg = tfidf_project.with_output_dirs(tmp_path / f"r{i}", tmp_path / f"m{i}")
        sel = stages.tune(cfg)
        stages.train_final(cfg)
        ev = stages.evaluate_test(cfg)
        runs.append((cfg, sel, ev))
    (c0, s0, e0), (c1, s1, e1) = runs
    assert s0["protocol"]["folds_sha256"] == s1["protocol"]["folds_sha256"]
    assert {k: v["C"] for k, v in s0["families"].items()} == {
        k: v["C"] for k, v in s1["families"].items()
    }
    cols = ["family", "fold", "C", "accuracy", "macro_f1"]
    pd.testing.assert_frame_equal(
        pd.read_csv(c0.paths.reports_dir / "cv" / "fold_results.csv")[cols],
        pd.read_csv(c1.paths.reports_dir / "cv" / "fold_results.csv")[cols],
    )
    for name in e0["models"]:
        assert e0["models"][name]["predictions_sha256"] == e1["models"][name]["predictions_sha256"]


def test_unknown_family_rejected(tfidf_project):
    with pytest.raises(ValueError, match="Unknown families"):
        stages.tune(tfidf_project, families=["nope"])


def test_train_requires_tuning(tfidf_project):
    with pytest.raises(FileNotFoundError):
        stages.train_final(tfidf_project)


def test_benchmark_runs_in_subprocess(tfidf_project):
    stages.tune(tfidf_project)
    stages.train_final(tfidf_project)
    result = run_benchmarks(tfidf_project, ["tfidf_word"])
    m = result["models"]["tfidf_word"]
    assert m["single_message"]["runs"] == tfidf_project.benchmark.single_message_runs
    assert m["single_message"]["p50_ms"] > 0
    assert m["bundle_size_mb"] > 0
    saved = read_json(tfidf_project.paths.reports_dir / "benchmark" / "latency.json")
    assert json.dumps(saved["models"]) == json.dumps(result["models"])


def test_seed_sensitivity(tfidf_project):
    result = stages.seed_sensitivity(tfidf_project, [1, 2])
    assert result["seeds"] == [1, 2]
    assert len(result["per_seed"]) == 2
    assert result["per_seed"][1]["folds_sha256"] != result["per_seed"][2]["folds_sha256"]
    frame = pd.read_csv(tfidf_project.paths.reports_dir / "robustness" / "seed_sensitivity.csv")
    assert len(frame) == 2 * len(tfidf_project.families)
    assert set(frame["selected_C"]) <= set(tfidf_project.tuning.C_grid)
    assert frame.groupby("cv_seed")["is_champion"].sum().eq(1).all()
