import numpy as np
import pandas as pd
import pytest

from banking77.data import load_train
from banking77.splits import make_folds
from banking77.tuning import (
    paired_fold_differences,
    run_family_cv,
    select_configurations,
    summarize_cv,
)


def _cv(config, family):
    train = load_train(config)
    folds = make_folds(train.labels, config.cv.n_splits, config.cv.seed)
    return run_family_cv(config, config.families[family], train.texts, train.labels, folds), train


def test_tfidf_cv_produces_complete_oof(project):
    result, train = _cv(project, "tfidf_word")
    grid = project.tuning.C_grid
    assert len(result.fold_results) == project.cv.n_splits * len(grid)
    assert set(result.fold_results["C"]) == set(grid)
    assert result.fold_results["converged"].all()
    for C in grid:
        proba = result.oof_proba[C]
        assert proba.shape == (len(train), 77)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-9)
    assert sorted(result.classes.tolist()) == sorted(set(train.labels))


def test_cv_is_reproducible(project):
    a, _ = _cv(project, "tfidf_word_char")
    b, _ = _cv(project, "tfidf_word_char")
    cols = ["fold", "C", "accuracy", "macro_f1", "n_iter"]
    pd.testing.assert_frame_equal(a.fold_results[cols], b.fold_results[cols])
    for C in project.tuning.C_grid:
        np.testing.assert_array_equal(a.oof_proba[C], b.oof_proba[C])


def test_embedding_cv_uses_cache_keyed_on_texts(project, fake_encoder):
    result, _train = _cv(project, "fake_minilm")
    assert result.embedding_seconds is not None
    cache = list((project.paths.cache_dir / "embeddings").glob("*.npy"))
    assert len(cache) == 1
    again, _ = _cv(project, "fake_minilm")  # served from cache, identical
    np.testing.assert_array_equal(result.oof_proba[1.0], again.oof_proba[1.0])


def _fold_frame(values):
    rows = []
    for family, per_c in values.items():
        for C, scores in per_c.items():
            for fold, s in enumerate(scores):
                rows.append(
                    {
                        "family": family,
                        "fold": fold,
                        "C": C,
                        "accuracy": s,
                        "macro_f1": s,
                        "classifier_fit_seconds": 0.1,
                        "n_iter": 5,
                        "converged": True,
                    }
                )
    return pd.DataFrame(rows)


def test_selection_rule_ties_boundary_and_champion():
    grid = (0.1, 1.0, 10.0)
    frame = _fold_frame(
        {
            "a": {0.1: [0.5, 0.5], 1.0: [0.8, 0.8], 10.0: [0.8, 0.8]},  # tie -> smaller C (1.0)
            "b": {0.1: [0.6, 0.6], 1.0: [0.7, 0.7], 10.0: [0.9, 0.9]},  # best at the grid edge
        }
    )
    summary = summarize_cv(frame, "macro_f1")
    sel = select_configurations(summary, "macro_f1", grid)
    assert sel["families"]["a"]["C"] == 1.0
    assert not sel["families"]["a"]["selected_at_grid_boundary"]
    assert sel["families"]["b"]["C"] == 10.0
    assert sel["families"]["b"]["selected_at_grid_boundary"]
    assert sel["champion"] == "b"
    assert sel["family_ranking"] == ["b", "a"]
    paired = paired_fold_differences(frame, sel, "macro_f1")
    assert paired.loc[0, "mean_difference"] == pytest.approx(0.1)
    assert paired.loc[0, "folds_champion_better"] == 2
