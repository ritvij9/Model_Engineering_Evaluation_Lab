"""Experiment stages. Each reads the previous stage's outputs from disk.

tune      -> reports/v2/cv/          (training data only; selects C per family + champion)
train     -> models/v2/<family>/     (refit on the full training set, escalation threshold)
evaluate  -> reports/v2/test/        (official test set: secondary historical benchmark)
analyze   -> reports/v2/analysis/    (errors, calibration, coverage; OOF primary, test secondary)
benchmark -> reports/v2/benchmark/   (latency, model size, memory; see benchmark.py)
report    -> reports/v2/RESULTS.md   (generated from the files above; no hand-copied numbers)
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

from banking77.artifacts import save_bundle
from banking77.config import Config
from banking77.data import load_test, load_train
from banking77.evaluation import (
    bootstrap_comparison,
    classification_metrics,
    coverage_table,
    expected_calibration_error,
    labels_fingerprint,
    mcnemar_exact,
    predictions_frame,
    probabilistic_metrics,
    threshold_for_target_accuracy,
)
from banking77.inference import IntentClassifier
from banking77.models import build_classifier, build_features, build_pipeline
from banking77.reporting import environment_info, read_json, relative, write_csv, write_json
from banking77.splits import folds_fingerprint, make_folds
from banking77.tuning import (
    paired_fold_differences,
    run_family_cv,
    select_configurations,
    summarize_cv,
)

log = logging.getLogger("banking77")

TEST_SET_DISCLOSURE = (
    "The official BANKING77 test set was already examined in V1 (two models were scored on it "
    "and the results published). V2 never uses it for any choice: hyperparameters, the champion "
    "model and the escalation threshold are all selected by cross-validation on the training set. "
    "Because the test set has been seen before, V2 test results are a secondary historical "
    "benchmark, not an untouched independent evaluation."
)


def _dirs(config: Config) -> dict[str, Path]:
    r = config.paths.reports_dir
    return {
        "cv": r / "cv",
        "test": r / "test",
        "analysis": r / "analysis",
        "benchmark": r / "benchmark",
        "models": config.paths.models_dir,
    }


def _cache(config: Config) -> str:
    return str(config.paths.cache_dir / "embeddings")


def _families(config: Config, only: list[str] | None) -> list[str]:
    names = list(config.families)
    if only:
        unknown = sorted(set(only) - set(names))
        if unknown:
            raise ValueError(f"Unknown families {unknown}; configured: {names}")
        names = [n for n in names if n in only]
    return names


def _bool_column(series: pd.Series) -> np.ndarray:
    """Read a True/False column back from CSV regardless of how pandas typed it."""
    return series.astype(str).str.strip().str.lower().eq("true").to_numpy()


# --------------------------------------------------------------------------- tune
def tune(config: Config, families: list[str] | None = None) -> dict[str, Any]:
    out = _dirs(config)["cv"]
    train = load_train(config)
    folds = make_folds(train.labels, config.cv.n_splits, config.cv.seed)
    metric = config.cv.selection_metric
    names = _families(config, families)
    if set(names) != set(config.families):
        log.warning("Tuning a subset of families; the champion is chosen among %s only", names)

    fold_frames, results, timings = [], {}, {}
    for name in names:
        log.info("CV for family %s over C=%s", name, config.tuning.C_grid)
        start = time.perf_counter()
        result = run_family_cv(config, config.families[name], train.texts, train.labels, folds)
        timings[name] = {
            "total_seconds": time.perf_counter() - start,
            "embedding_seconds": result.embedding_seconds,
        }
        results[name] = result
        fold_frames.append(result.fold_results)

    fold_results = pd.concat(fold_frames, ignore_index=True)
    summary = summarize_cv(fold_results, metric)
    selection = select_configurations(summary, metric, config.tuning.C_grid)
    paired = paired_fold_differences(fold_results, selection, metric)

    fold_of = np.empty(len(train), dtype=np.int64)
    for i, (_, val_idx) in enumerate(folds):
        fold_of[val_idx] = i
    for name, result in results.items():
        C = selection["families"][name]["C"]
        proba = result.oof_proba[C]
        frame = predictions_frame(
            train.texts, train.labels, proba, result.classes, config.inference.top_k
        )
        frame.insert(0, "fold", fold_of)
        write_csv(out / f"oof_predictions_{name}.csv", frame)
        selection["families"][name]["oof_pooled"] = {
            **classification_metrics(train.labels, frame["predicted_label"].tolist()),
            **probabilistic_metrics(
                train.labels, proba, result.classes, config.evaluation.calibration_bins
            ),
        }

    selection.update(
        {
            "protocol": {
                "data": "official training set only (test set not loaded)",
                "n_splits": config.cv.n_splits,
                "cv_seed": config.cv.seed,
                "stratified": True,
                "folds_sha256": folds_fingerprint(folds),
                "train_sha256": train.sha256,
                "train_rows": len(train),
                "classifier": "LogisticRegression(lbfgs, multinomial)",
                "max_iter": config.tuning.max_iter,
                "tfidf_features_refit_per_fold": True,
                "embeddings_frozen_encoder_computed_once": True,
            },
            "timings": timings,
            "environment": environment_info(config.paths.root),
        }
    )
    write_csv(out / "fold_results.csv", fold_results)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "paired_fold_differences.csv", paired)
    write_json(out / "selection.json", selection)
    return selection


# --------------------------------------------------------------------------- train
def train_final(config: Config, families: list[str] | None = None) -> dict[str, Any]:
    dirs = _dirs(config)
    selection = read_json(dirs["cv"] / "selection.json")
    train = load_train(config)
    trained = {}
    for name in _families(config, families):
        if name not in selection["families"]:
            raise RuntimeError(f"No CV selection for {name}; run `banking77 tune` first")
        family = config.families[name]
        chosen = selection["families"][name]
        C = float(chosen["C"])
        oof = pd.read_csv(dirs["cv"] / f"oof_predictions_{name}.csv", keep_default_na=False)
        escalation = threshold_for_target_accuracy(
            oof["confidence"].to_numpy(),
            _bool_column(oof["correct"]),
            config.inference.escalation_target_accuracy,
        )
        escalation["source"] = "out-of-fold CV predictions on the training set"

        pipeline = build_pipeline(
            family,
            C,
            config.tuning.max_iter,
            config.seed,
            cache_dir=_cache(config) if family.kind == "embedding" else None,
        )
        log.info("Fitting final %s (C=%s) on %d training examples", name, C, len(train))
        start = time.perf_counter()
        pipeline.fit(train.texts, train.labels)
        fit_seconds = time.perf_counter() - start

        metadata = {
            "family": name,
            "kind": family.kind,
            "family_params": family.params,
            "C": C,
            "max_iter": config.tuning.max_iter,
            "seed": config.seed,
            "n_iter": int(np.max(pipeline.named_steps["classifier"].n_iter_)),
            "selected_by": (
                f"{config.cv.n_splits}-fold stratified CV, mean {selection['selection_metric']}"
            ),
            "is_champion": name == selection["champion"],
            "cv": {k: v for k, v in chosen.items() if k != "oof_pooled"},
            "top_k": config.inference.top_k,
            "escalation": escalation,
            "training_data": {"sha256": train.sha256, "rows": len(train)},
            "fit_seconds": fit_seconds,
            "environment": environment_info(config.paths.root),
        }
        bundle = save_bundle(pipeline, dirs["models"] / name, metadata)
        trained[name] = {
            "bundle": relative(bundle, config.paths.root),
            "C": C,
            "fit_seconds": fit_seconds,
            "escalation": escalation,
        }
    write_json(
        config.paths.reports_dir / "models.json",
        {"champion": selection["champion"], "models": trained},
    )
    return trained


# --------------------------------------------------------------------------- evaluate
def evaluate_test(config: Config, families: list[str] | None = None) -> dict[str, Any]:
    dirs = _dirs(config)
    out = dirs["test"]
    selection = read_json(dirs["cv"] / "selection.json")
    test = load_test(config)
    names = _families(config, families)
    metrics, preds, correct = {}, {}, {}
    for name in names:
        clf = IntentClassifier.load(dirs["models"] / name)
        start = time.perf_counter()
        proba = clf.predict_proba(test.texts)
        seconds = time.perf_counter() - start
        frame = predictions_frame(
            test.texts, test.labels, proba, clf.labels, config.inference.top_k
        )
        write_csv(out / f"predictions_{name}.csv", frame)
        report = pd.DataFrame(
            classification_report(
                test.labels, frame["predicted_label"], output_dict=True, zero_division=0
            )
        ).T
        report.index.name = "intent"
        write_csv(out / f"classification_report_{name}.csv", report.reset_index())
        threshold = clf.threshold
        routed = frame["confidence"] >= threshold
        metrics[name] = {
            "C": clf.metadata["C"],
            **classification_metrics(test.labels, frame["predicted_label"].tolist()),
            **probabilistic_metrics(
                test.labels, proba, clf.labels, config.evaluation.calibration_bins
            ),
            "escalation_at_stored_threshold": {
                "threshold": threshold,
                "target_accuracy": clf.metadata["escalation"]["target_accuracy"],
                "coverage": float(routed.mean()),
                "selective_accuracy": float(frame.loc[routed, "correct"].mean()),
                "target_met_on_test": bool(
                    frame.loc[routed, "correct"].mean()
                    >= clf.metadata["escalation"]["target_accuracy"]
                ),
            },
            "batch_predict_seconds_all_test": seconds,
            "predictions_sha256": labels_fingerprint(frame["predicted_label"].tolist()),
        }
        preds[name] = frame["predicted_label"].tolist()
        correct[name] = frame["correct"].to_numpy()

    champion = selection["champion"]
    comparisons = []
    if champion in preds:
        for other in names:
            if other == champion:
                continue
            boot = bootstrap_comparison(
                test.labels,
                {champion: preds[champion], other: preds[other]},
                reference=other,
                n_samples=config.evaluation.bootstrap_samples,
                seed=config.evaluation.bootstrap_seed,
            ).set_index("model")
            row = boot.loc[champion]
            comparisons.append(
                {
                    "champion": champion,
                    "other": other,
                    "accuracy_delta": metrics[champion]["accuracy"] - metrics[other]["accuracy"],
                    "accuracy_delta_ci95": [
                        row[f"accuracy_delta_vs_{other}_ci_low"],
                        row[f"accuracy_delta_vs_{other}_ci_high"],
                    ],
                    "macro_f1_delta": metrics[champion]["macro_f1"] - metrics[other]["macro_f1"],
                    "macro_f1_delta_ci95": [
                        row[f"macro_f1_delta_vs_{other}_ci_low"],
                        row[f"macro_f1_delta_vs_{other}_ci_high"],
                    ],
                    "mcnemar": mcnemar_exact(correct[champion], correct[other]),
                }
            )
        cis = bootstrap_comparison(
            test.labels,
            preds,
            reference=champion,
            n_samples=config.evaluation.bootstrap_samples,
            seed=config.evaluation.bootstrap_seed,
        ).set_index("model")
        for name in names:
            metrics[name]["accuracy_ci95"] = [
                cis.loc[name, "accuracy_ci_low"],
                cis.loc[name, "accuracy_ci_high"],
            ]
            metrics[name]["macro_f1_ci95"] = [
                cis.loc[name, "macro_f1_ci_low"],
                cis.loc[name, "macro_f1_ci_high"],
            ]

    v1 = None
    if config.paths.v1_test_summary.is_file():
        v1 = read_json(config.paths.v1_test_summary)["metrics"]
    summary = {
        "test_set_status": "secondary historical benchmark (previously examined in V1)",
        "disclosure": TEST_SET_DISCLOSURE,
        "used_for_selection": False,
        "test_sha256": test.sha256,
        "test_rows": len(test),
        "champion_selected_by_cv": champion,
        "models": metrics,
        "champion_vs_others": comparisons,
        "v1_recorded_results": v1,
        "environment": environment_info(config.paths.root),
    }
    write_json(out / "summary.json", summary)
    rows = [
        {
            "model": n,
            "C": m["C"],
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "nll": m["nll"],
            "ece": m["ece"],
            "errors": m["errors"],
            "n": m["n"],
        }
        for n, m in metrics.items()
    ]
    write_csv(out / "comparison.csv", pd.DataFrame(rows))
    return summary


# --------------------------------------------------------------------------- analyze
def _confusions(
    frame: pd.DataFrame, examples: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Directed confusions, undirected intent pairs and high-confidence error examples."""
    errors = frame[~frame["correct"].astype(bool)]
    if errors.empty:
        empty = pd.DataFrame
        return (
            empty(columns=["true_label", "predicted_label", "count"]),
            empty(columns=["intent_pair", "count"]),
            empty(columns=["true_label", "predicted_label", "confidence", "text"]),
        )
    directed = (
        errors.groupby(["true_label", "predicted_label"])
        .size()
        .rename("count")
        .reset_index()
        .sort_values(["count", "true_label"], ascending=[False, True])
    )
    pair = errors.apply(
        lambda r: " <-> ".join(sorted([r["true_label"], r["predicted_label"]])), axis=1
    )
    undirected = pair.value_counts().rename_axis("intent_pair").rename("count").reset_index()
    sample_rows = []
    for _, row in directed.head(15).iterrows():
        subset = errors[
            (errors["true_label"] == row["true_label"])
            & (errors["predicted_label"] == row["predicted_label"])
        ]
        subset = subset.sort_values("confidence", ascending=False).head(examples)
        for _, ex in subset.iterrows():
            sample_rows.append(
                {
                    "true_label": ex["true_label"],
                    "predicted_label": ex["predicted_label"],
                    "confidence": ex["confidence"],
                    "text": ex["text"],
                }
            )
    directed = directed.reset_index(drop=True)
    return directed, undirected, pd.DataFrame(sample_rows)


def _per_class(frame: pd.DataFrame) -> pd.DataFrame:
    report = pd.DataFrame(
        classification_report(
            frame["true_label"], frame["predicted_label"], output_dict=True, zero_division=0
        )
    ).T
    report = report.drop(index=["accuracy", "macro avg", "weighted avg"], errors="ignore")
    report.index.name = "intent"
    return report.reset_index().sort_values(["f1-score", "intent"]).reset_index(drop=True)


def v1_holdout_correction(config: Config) -> dict[str, Any]:
    """Redo V1's MiniLM validation error analysis with the C V1 actually selected (C=10).

    V1 saved ``reports/minilm_errors.csv`` from the C=1 model although C=10 was
    selected. This reproduces V1's exact 80/20 holdout (seed 42, stratified) and
    analyses the C=10 model. Training data only.
    """
    name = next((n for n, f in config.families.items() if f.kind == "embedding"), None)
    if name is None:
        return {}
    train = load_train(config)
    embedder = build_features(config.families[name], cache_dir=_cache(config))
    E = embedder.transform(train.texts)
    idx = np.arange(len(train))
    y = np.asarray(train.labels, dtype=object)
    tr, va = train_test_split(idx, test_size=0.20, random_state=42, stratify=y)
    clf = build_classifier(10.0, config.tuning.max_iter, 42).fit(E[tr], y[tr])
    proba = clf.predict_proba(E[va])
    frame = predictions_frame(
        [train.texts[i] for i in va], y[va].tolist(), proba, clf.classes_, config.inference.top_k
    )
    out = _dirs(config)["analysis"] / "v1_correction"
    write_csv(out / "minilm_C10_v1_holdout_errors.csv", frame[~frame["correct"]])
    directed, undirected, _ = _confusions(frame, config.evaluation.error_examples_per_pair)
    write_csv(out / "minilm_C10_v1_holdout_confusions.csv", directed)
    write_csv(out / "minilm_C10_v1_holdout_per_class.csv", _per_class(frame))
    result = {
        "purpose": "Corrects V1 MiniLM error analysis, which used C=1 instead of the selected C=10",
        "split": "V1 holdout: train_test_split(test_size=0.2, random_state=42, stratify=labels)",
        "C": 10.0,
        **classification_metrics(frame["true_label"].tolist(), frame["predicted_label"].tolist()),
        "v1_recorded_validation_macro_f1_C10": 0.9223665511024036,
        "top_undirected_confusions": undirected.head(10).to_dict(orient="records"),
    }
    write_json(out / "summary.json", result)
    return result


def analyze(config: Config, families: list[str] | None = None) -> dict[str, Any]:
    dirs = _dirs(config)
    out = dirs["analysis"]
    selection = read_json(dirs["cv"] / "selection.json")
    champion = selection["champion"]
    ev = config.evaluation
    summary: dict[str, Any] = {"champion": champion, "families": {}}
    for name in _families(config, families):
        family_summary = {}
        for source, path in (
            ("oof", dirs["cv"] / f"oof_predictions_{name}.csv"),
            ("test", dirs["test"] / f"predictions_{name}.csv"),
        ):
            if not path.is_file():
                continue
            frame = pd.read_csv(path, keep_default_na=False)
            frame["correct"] = _bool_column(frame["correct"])
            conf = frame["confidence"].to_numpy()
            ok = frame["correct"].to_numpy()
            ece, mce, reliability = expected_calibration_error(conf, ok, ev.calibration_bins)
            write_csv(out / f"reliability_{source}_{name}.csv", reliability)
            coverage = coverage_table(conf, ok, ev.coverage_thresholds)
            write_csv(out / f"coverage_{source}_{name}.csv", coverage)
            per_class = _per_class(frame)
            write_csv(out / f"per_class_{source}_{name}.csv", per_class)
            directed, undirected, examples = _confusions(frame, ev.error_examples_per_pair)
            write_csv(out / f"confusions_{source}_{name}.csv", directed)
            write_csv(out / f"confusion_pairs_{source}_{name}.csv", undirected)
            write_csv(out / f"error_examples_{source}_{name}.csv", examples)
            family_summary[source] = {
                "n": len(frame),
                "errors": int((~frame["correct"]).sum()),
                "ece": ece,
                "mce": mce,
                "mean_confidence": float(conf.mean()),
                "mean_confidence_correct": float(conf[ok].mean()),
                "mean_confidence_errors": float(conf[~ok].mean()) if (~ok).any() else None,
                "weakest_intents": per_class.head(5)[["intent", "f1-score", "support"]].to_dict(
                    orient="records"
                ),
                "top_confusion_pairs": undirected.head(5).to_dict(orient="records"),
            }
        summary["families"][name] = family_summary

    test_paths = {n: dirs["test"] / f"predictions_{n}.csv" for n in config.families}
    if all(p.is_file() for p in test_paths.values()):
        frames = {n: pd.read_csv(p, keep_default_na=False) for n, p in test_paths.items()}
        ok = {n: _bool_column(f["correct"]) for n, f in frames.items()}
        flips = []
        for other in frames:
            if other == champion:
                continue
            flips.append(
                {
                    "champion": champion,
                    "other": other,
                    "other_wrong_champion_right": int((ok[champion] & ~ok[other]).sum()),
                    "other_right_champion_wrong": int((~ok[champion] & ok[other]).sum()),
                    "both_wrong": int((~ok[champion] & ~ok[other]).sum()),
                }
            )
        summary["test_error_overlap"] = flips

    summary["v1_correction"] = v1_holdout_correction(config)
    write_json(out / "summary.json", summary)
    return summary


# --------------------------------------------------------------------------- robustness
def seed_sensitivity(config: Config, seeds: list[int]) -> dict[str, Any]:
    """Repeat the full equal-treatment CV with other fold seeds (training set only).

    Checks that the selected C values and the champion are not an artefact of one
    particular fold assignment. Results are informational: the official selection
    remains the one made with ``cv.seed``.
    """
    train = load_train(config)
    metric = config.cv.selection_metric
    rows, per_seed = [], {}
    for seed in seeds:
        folds = make_folds(train.labels, config.cv.n_splits, seed)
        frames = []
        for name, family in config.families.items():
            log.info("Seed %d: CV for %s", seed, name)
            frames.append(
                run_family_cv(config, family, train.texts, train.labels, folds).fold_results
            )
        fold_results = pd.concat(frames, ignore_index=True)
        summary = summarize_cv(fold_results, metric)
        selection = select_configurations(summary, metric, config.tuning.C_grid)
        per_seed[seed] = {
            "champion": selection["champion"],
            "folds_sha256": folds_fingerprint(folds),
        }
        for fam, chosen in selection["families"].items():
            rows.append(
                {
                    "cv_seed": seed,
                    "family": fam,
                    "selected_C": chosen["C"],
                    "cv_mean_macro_f1": chosen["cv_mean_macro_f1"],
                    "cv_std_macro_f1": chosen["cv_std_macro_f1"],
                    "is_champion": fam == selection["champion"],
                }
            )
    frame = pd.DataFrame(rows)
    out = config.paths.reports_dir / "robustness"
    write_csv(out / "seed_sensitivity.csv", frame)
    agg = (
        frame.groupby("family")
        .agg(
            seeds=("cv_seed", "nunique"),
            mean_of_cv_macro_f1=("cv_mean_macro_f1", "mean"),
            sd_across_seeds=("cv_mean_macro_f1", "std"),
            selected_C_values=("selected_C", lambda s: sorted(set(s))),
            times_champion=("is_champion", "sum"),
        )
        .reset_index()
    )
    result = {
        "seeds": seeds,
        "n_splits": config.cv.n_splits,
        "per_seed": per_seed,
        "summary": agg.to_dict(orient="records"),
        "champion_stable": len({v["champion"] for v in per_seed.values()}) == 1,
    }
    write_json(out / "seed_sensitivity.json", result)
    return result
