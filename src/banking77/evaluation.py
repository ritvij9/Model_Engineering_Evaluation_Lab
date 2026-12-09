"""Metrics: classification quality, calibration, selective prediction and statistics."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)


def classification_metrics(y_true: Sequence[str], y_pred: Sequence[str]) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "n": len(y_true),
        "errors": int(np.sum(np.asarray(y_true) != np.asarray(y_pred))),
    }


def expected_calibration_error(
    confidence: np.ndarray, correct: np.ndarray, n_bins: int
) -> tuple[float, float, pd.DataFrame]:
    """Top-label ECE and MCE with equal-width bins; also returns the reliability table."""
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Right-closed bins; confidence 0 goes into the first bin.
    bins = np.clip(np.digitize(confidence, edges[1:-1], right=True), 0, n_bins - 1)
    rows = []
    ece = 0.0
    mce = 0.0
    n = len(confidence)
    for b in range(n_bins):
        mask = bins == b
        count = int(mask.sum())
        if count == 0:
            rows.append(
                {
                    "bin_lower": edges[b],
                    "bin_upper": edges[b + 1],
                    "count": 0,
                    "mean_confidence": np.nan,
                    "accuracy": np.nan,
                    "gap": np.nan,
                }
            )
            continue
        conf = float(confidence[mask].mean())
        acc = float(correct[mask].mean())
        gap = abs(acc - conf)
        ece += (count / n) * gap
        mce = max(mce, gap)
        rows.append(
            {
                "bin_lower": edges[b],
                "bin_upper": edges[b + 1],
                "count": count,
                "mean_confidence": conf,
                "accuracy": acc,
                "gap": gap,
            }
        )
    return float(ece), float(mce), pd.DataFrame(rows)


def probabilistic_metrics(
    y_true: Sequence[str], proba: np.ndarray, classes: Sequence[str], n_bins: int
) -> dict[str, float]:
    classes = np.asarray(classes)
    index = {c: i for i, c in enumerate(classes)}
    true_idx = np.array([index[y] for y in y_true])
    proba = np.asarray(proba, dtype=float)
    n = len(true_idx)
    p_true = proba[np.arange(n), true_idx]
    onehot = np.zeros_like(proba)
    onehot[np.arange(n), true_idx] = 1.0
    order = np.argsort(-proba, axis=1, kind="stable")
    confidence = proba[np.arange(n), order[:, 0]]
    correct = order[:, 0] == true_idx
    ece, mce, _ = expected_calibration_error(confidence, correct, n_bins)
    return {
        "nll": float(-np.mean(np.log(np.clip(p_true, 1e-15, 1.0)))),
        "brier": float(np.mean(np.sum((proba - onehot) ** 2, axis=1))),
        "ece": ece,
        "mce": mce,
        "mean_confidence": float(confidence.mean()),
        "top3_accuracy": float(np.mean(np.any(order[:, :3] == true_idx[:, None], axis=1))),
        "top5_accuracy": float(np.mean(np.any(order[:, :5] == true_idx[:, None], axis=1))),
    }


def coverage_table(
    confidence: np.ndarray, correct: np.ndarray, thresholds: Sequence[float]
) -> pd.DataFrame:
    """Auto-route when confidence >= threshold; escalate the rest to a human."""
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    rows = []
    for t in thresholds:
        routed = confidence >= t
        n_routed = int(routed.sum())
        rows.append(
            {
                "threshold": float(t),
                "coverage": n_routed / len(confidence),
                "escalation_rate": 1 - n_routed / len(confidence),
                "selective_accuracy": float(correct[routed].mean()) if n_routed else np.nan,
                "auto_routed_errors": int((~correct[routed]).sum()),
                "escalated": int(len(confidence) - n_routed),
                "escalated_that_were_correct": int(correct[~routed].sum()),
            }
        )
    return pd.DataFrame(rows)


def threshold_for_target_accuracy(
    confidence: np.ndarray, correct: np.ndarray, target: float
) -> dict[str, float]:
    """Lowest threshold (max coverage) whose auto-routed accuracy is >= target.

    Candidate thresholds are the observed confidences. Returns threshold 1.0
    (escalate nearly everything) if no threshold reaches the target.
    """
    confidence = np.asarray(confidence, dtype=float)
    correct = np.asarray(correct, dtype=bool)
    order = np.argsort(-confidence, kind="stable")
    conf_sorted = confidence[order]
    cum_acc = np.cumsum(correct[order]) / np.arange(1, len(order) + 1)
    # A threshold t routes every item with confidence >= t, so only cut at the
    # last position of each run of equal confidences.
    last_of_run = np.r_[conf_sorted[1:] != conf_sorted[:-1], True]
    ok = np.where(last_of_run & (cum_acc >= target))[0]
    if ok.size == 0:
        return {
            "threshold": 1.0,
            "coverage": 0.0,
            "selective_accuracy": float("nan"),
            "target_accuracy": target,
            "target_reached": False,
        }
    k = ok.max()
    return {
        "threshold": float(conf_sorted[k]),
        "coverage": float((k + 1) / len(order)),
        "selective_accuracy": float(cum_acc[k]),
        "target_accuracy": target,
        "target_reached": True,
    }


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> dict[str, float]:
    """Exact (binomial) McNemar test on paired correctness."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    only_a = int(np.sum(a & ~b))
    only_b = int(np.sum(~a & b))
    n = only_a + only_b
    p = float(binomtest(only_a, n, 0.5).pvalue) if n else 1.0
    return {
        "only_a_correct": only_a,
        "only_b_correct": only_b,
        "both_wrong": int(np.sum(~a & ~b)),
        "p_value": p,
    }


def bootstrap_comparison(
    y_true: Sequence[str],
    predictions: Mapping[str, Sequence[str]],
    reference: str,
    n_samples: int,
    seed: int,
) -> pd.DataFrame:
    """Percentile bootstrap CIs for accuracy and macro-F1, and paired deltas vs ``reference``.

    The same resampled indices are used for every model, so deltas are paired.
    """
    y = np.asarray(y_true)
    labels, y_codes = np.unique(y, return_inverse=True)
    codes = {}
    lookup = {label: i for i, label in enumerate(labels)}
    for name, pred in predictions.items():
        codes[name] = np.array([lookup.get(p, -1) for p in pred])
    rng = np.random.default_rng(seed)
    n = len(y)
    stats: dict[str, dict[str, list[float]]] = {
        name: {"accuracy": [], "macro_f1": []} for name in predictions
    }
    for _ in range(n_samples):
        idx = rng.integers(0, n, n)
        yt = y_codes[idx]
        for name, pred in codes.items():
            pt = pred[idx]
            stats[name]["accuracy"].append(float(np.mean(yt == pt)))
            stats[name]["macro_f1"].append(_macro_f1_codes(yt, pt, len(labels)))
    rows = []
    for name in predictions:
        row = {"model": name}
        for metric in ("accuracy", "macro_f1"):
            values = np.asarray(stats[name][metric])
            row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = np.percentile(values, [2.5, 97.5])
            if name != reference:
                delta = values - np.asarray(stats[reference][metric])
                row[f"{metric}_delta_vs_{reference}_mean"] = float(delta.mean())
                row[f"{metric}_delta_vs_{reference}_ci_low"] = float(np.percentile(delta, 2.5))
                row[f"{metric}_delta_vs_{reference}_ci_high"] = float(np.percentile(delta, 97.5))
        rows.append(row)
    return pd.DataFrame(rows)


def _macro_f1_codes(y: np.ndarray, p: np.ndarray, n_labels: int) -> float:
    """Fast macro-F1 over labels present in y or p (matches sklearn's default)."""
    tp = np.bincount(y[y == p], minlength=n_labels).astype(float)
    true_count = np.bincount(y, minlength=n_labels).astype(float)
    pred_count = np.bincount(p[p >= 0], minlength=n_labels).astype(float)
    present = (true_count + pred_count) > 0
    denom = true_count + pred_count
    f1 = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    return float(f1[present].mean())


def predictions_frame(
    texts: Sequence[str], y_true: Sequence[str], proba: np.ndarray, classes: Sequence[str], k: int
) -> pd.DataFrame:
    """Standard per-example prediction table used for OOF and test predictions."""
    classes = np.asarray(classes)
    proba = np.asarray(proba, dtype=float)
    order = np.argsort(-proba, axis=1, kind="stable")
    n = len(texts)
    index = {c: i for i, c in enumerate(classes)}
    frame = pd.DataFrame(
        {
            "text": list(texts),
            "true_label": list(y_true),
            "predicted_label": classes[order[:, 0]],
            "confidence": proba[np.arange(n), order[:, 0]],
            "true_label_probability": proba[np.arange(n), [index[y] for y in y_true]],
        }
    )
    frame["correct"] = frame["true_label"] == frame["predicted_label"]
    for j in range(k):
        frame[f"top{j + 1}_label"] = classes[order[:, j]]
        frame[f"top{j + 1}_probability"] = proba[np.arange(n), order[:, j]]
    return frame


def labels_fingerprint(labels: Sequence[str]) -> str:
    """SHA-256 of a prediction sequence; equal fingerprints mean identical predictions."""
    return hashlib.sha256("\n".join(labels).encode("utf-8")).hexdigest()
