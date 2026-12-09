"""Equal-treatment hyperparameter selection by stratified K-fold CV on the training set.

Protocol (identical for every family):

* the same stratified folds (one seed),
* the same logistic-regression grid over C,
* the same selection metric (mean validation macro-F1 across folds),
* feature extractors that learn from data (TF-IDF) are refit inside every fold,
  so no validation fold leaks into its own features. The frozen MiniLM encoder
  learns nothing from BANKING77, so its embeddings are computed once.

The official test set is never loaded here.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, f1_score

from banking77.config import Config, FamilyConfig
from banking77.models import build_classifier, build_features
from banking77.splits import Fold


@dataclass
class FamilyCVResult:
    family: str
    fold_results: pd.DataFrame  # one row per (fold, C)
    oof_proba: dict[float, np.ndarray]  # C -> (n_samples, n_classes) out-of-fold probabilities
    classes: np.ndarray
    embedding_seconds: float | None


def _fit_grid_on_fold(
    fold_id: int,
    X_train,
    y_train: np.ndarray,
    X_val,
    y_val: np.ndarray,
    C_grid: tuple[float, ...],
    max_iter: int,
    seed: int,
    feature_seconds: float,
) -> tuple[int, list[dict], dict[float, np.ndarray], np.ndarray]:
    rows = []
    probas = {}
    classes = None
    for C in C_grid:
        clf = build_classifier(C, max_iter, seed)
        start = time.perf_counter()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            clf.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - start
        proba = clf.predict_proba(X_val)
        pred = clf.classes_[np.argmax(proba, axis=1)]
        classes = clf.classes_
        probas[C] = proba
        rows.append(
            {
                "fold": fold_id,
                "C": C,
                "accuracy": accuracy_score(y_val, pred),
                "macro_f1": f1_score(y_val, pred, average="macro", zero_division=0),
                "classifier_fit_seconds": fit_seconds,
                "feature_fit_seconds": feature_seconds,
                "n_iter": int(np.max(clf.n_iter_)),
                "converged": not any(issubclass(w.category, ConvergenceWarning) for w in caught),
                "n_train": len(y_train),
                "n_val": len(y_val),
            }
        )
    return fold_id, rows, probas, classes


def _tfidf_fold(fold_id, family, texts, y, train_idx, val_idx, C_grid, max_iter, seed):
    features = clone(build_features(family))
    start = time.perf_counter()
    X_train = features.fit_transform(texts[train_idx])
    X_val = features.transform(texts[val_idx])
    feature_seconds = time.perf_counter() - start
    return _fit_grid_on_fold(
        fold_id, X_train, y[train_idx], X_val, y[val_idx], C_grid, max_iter, seed, feature_seconds
    )


def run_family_cv(
    config: Config,
    family: FamilyConfig,
    texts: list[str],
    labels: list[str],
    folds: list[Fold],
    n_jobs: int | None = None,
) -> FamilyCVResult:
    texts_arr = np.asarray(texts, dtype=object)
    y = np.asarray(labels, dtype=object)
    grid = config.tuning.C_grid
    max_iter = config.tuning.max_iter
    seed = config.seed
    n_jobs = config.cv.n_jobs if n_jobs is None else n_jobs
    embedding_seconds = None

    if family.kind == "tfidf":
        outputs = Parallel(n_jobs=n_jobs)(
            delayed(_tfidf_fold)(i, family, texts_arr, y, tr, va, grid, max_iter, seed)
            for i, (tr, va) in enumerate(folds)
        )
    elif family.kind == "embedding":
        embedder = build_features(family, cache_dir=str(config.paths.cache_dir / "embeddings"))
        start = time.perf_counter()
        E = embedder.fit(texts).transform(texts)
        embedding_seconds = time.perf_counter() - start
        outputs = Parallel(n_jobs=n_jobs)(
            delayed(_fit_grid_on_fold)(i, E[tr], y[tr], E[va], y[va], grid, max_iter, seed, 0.0)
            for i, (tr, va) in enumerate(folds)
        )
    else:  # pragma: no cover - config validation prevents this
        raise ValueError(family.kind)

    classes = outputs[0][3]
    n_classes = len(classes)
    oof = {C: np.full((len(y), n_classes), np.nan) for C in grid}
    rows = []
    for (_fold_id, fold_rows, probas, fold_classes), (_, val_idx) in zip(
        outputs, folds, strict=True
    ):
        if not np.array_equal(fold_classes, classes):
            raise RuntimeError("Folds disagree on the class set; stratification failed")
        rows.extend(fold_rows)
        for C, proba in probas.items():
            oof[C][val_idx] = proba
    for C, matrix in oof.items():
        if np.isnan(matrix).any():
            raise RuntimeError(f"Out-of-fold probabilities incomplete for C={C}")
    frame = pd.DataFrame(rows)
    frame.insert(0, "family", family.name)
    return FamilyCVResult(family.name, frame, oof, np.asarray(classes), embedding_seconds)


def summarize_cv(fold_results: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Mean/std per (family, C), plus a per-family rank by the selection metric."""
    summary = (
        fold_results.groupby(["family", "C"])
        .agg(
            mean_accuracy=("accuracy", "mean"),
            std_accuracy=("accuracy", "std"),
            mean_macro_f1=("macro_f1", "mean"),
            std_macro_f1=("macro_f1", "std"),
            mean_classifier_fit_seconds=("classifier_fit_seconds", "mean"),
            max_n_iter=("n_iter", "max"),
            all_converged=("converged", "all"),
        )
        .reset_index()
    )
    key = f"mean_{metric}"
    # Rank by the metric; ties broken toward stronger regularization (smaller C).
    summary = summary.sort_values(["family", key, "C"], ascending=[True, False, True])
    summary["rank_in_family"] = summary.groupby("family").cumcount() + 1
    return summary.reset_index(drop=True)


def select_configurations(summary: pd.DataFrame, metric: str, C_grid: tuple[float, ...]) -> dict:
    """Best C per family, the overall champion, and grid-boundary warnings."""
    key = f"mean_{metric}"
    best = summary[summary["rank_in_family"] == 1].set_index("family")
    families = {}
    for family, row in best.iterrows():
        C = float(row["C"])
        families[family] = {
            "C": C,
            f"cv_{key}": float(row[key]),
            f"cv_std_{metric}": float(row[f"std_{metric}"]),
            "cv_mean_accuracy": float(row["mean_accuracy"]),
            "cv_mean_macro_f1": float(row["mean_macro_f1"]),
            "all_folds_converged": bool(row["all_converged"]),
            "selected_at_grid_boundary": C in (min(C_grid), max(C_grid)),
        }
    ranking = sorted(families, key=lambda f: (-families[f][f"cv_{key}"], f))
    return {
        "selection_metric": metric,
        "selection_rule": "highest mean CV score; ties -> smaller C; champion = best family",
        "C_grid": list(C_grid),
        "families": families,
        "family_ranking": ranking,
        "champion": ranking[0],
    }


def paired_fold_differences(
    fold_results: pd.DataFrame, selection: dict, metric: str
) -> pd.DataFrame:
    """Per-fold metric differences between the champion and every other selected family."""
    champion = selection["champion"]
    chosen = {f: v["C"] for f, v in selection["families"].items()}
    picked = fold_results[
        fold_results.apply(lambda r: np.isclose(r["C"], chosen[r["family"]]), axis=1)
    ]
    wide = picked.pivot(index="fold", columns="family", values=metric)
    rows = []
    for other in wide.columns:
        if other == champion:
            continue
        diff = wide[champion] - wide[other]
        rows.append(
            {
                "champion": champion,
                "other": other,
                "metric": metric,
                "mean_difference": float(diff.mean()),
                "std_difference": float(diff.std(ddof=1)),
                "min_difference": float(diff.min()),
                "folds_champion_better": int((diff > 0).sum()),
                "n_folds": len(diff),
            }
        )
    return pd.DataFrame(rows)
