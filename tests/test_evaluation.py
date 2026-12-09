import numpy as np
import pytest
from sklearn.metrics import accuracy_score, f1_score

from banking77.evaluation import (
    _macro_f1_codes,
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


def test_classification_metrics_match_sklearn():
    rng = np.random.default_rng(0)
    y = rng.choice(list("abcde"), 200)
    p = np.where(rng.random(200) < 0.7, y, rng.choice(list("abcde"), 200))
    m = classification_metrics(y, p)
    assert m["accuracy"] == pytest.approx(accuracy_score(y, p))
    assert m["macro_f1"] == pytest.approx(f1_score(y, p, average="macro"))
    assert m["errors"] == int(np.sum(y != p))


def test_fast_macro_f1_matches_sklearn():
    rng = np.random.default_rng(1)
    for _ in range(20):
        y = rng.integers(0, 10, 300)
        p = np.where(rng.random(300) < 0.6, y, rng.integers(0, 10, 300))
        assert _macro_f1_codes(y, p, 10) == pytest.approx(f1_score(y, p, average="macro"))


def test_ece_zero_when_confidence_equals_accuracy():
    # Bin [0.7, 0.8]: confidence 0.75 with exactly 75% correct.
    conf = np.full(400, 0.75)
    correct = np.array([1, 1, 1, 0] * 100, dtype=bool)
    ece, mce, table = expected_calibration_error(conf, correct, n_bins=10)
    assert ece == pytest.approx(0.0)
    assert mce == pytest.approx(0.0)
    assert table["count"].sum() == 400


def test_ece_known_value():
    conf = np.array([0.9] * 10)
    correct = np.array([True] * 6 + [False] * 4)
    ece, _, _ = expected_calibration_error(conf, correct, n_bins=10)
    assert ece == pytest.approx(0.3)


def test_probabilistic_metrics_perfect_and_uniform():
    classes = ["a", "b", "c"]
    y = ["a", "b", "c", "a"]
    perfect = np.eye(3)[[0, 1, 2, 0]]
    m = probabilistic_metrics(y, perfect, classes, n_bins=10)
    assert m["nll"] == pytest.approx(0.0, abs=1e-9)
    assert m["brier"] == pytest.approx(0.0)
    assert m["top3_accuracy"] == 1.0
    uniform = np.full((4, 3), 1 / 3)
    assert probabilistic_metrics(y, uniform, classes, 10)["nll"] == pytest.approx(np.log(3))


def test_coverage_table_monotone():
    rng = np.random.default_rng(2)
    conf = rng.random(500)
    correct = rng.random(500) < conf
    table = coverage_table(conf, correct, [0.0, 0.2, 0.5, 0.8, 0.95])
    assert table["coverage"].is_monotonic_decreasing
    assert table.loc[0, "coverage"] == 1.0
    assert (table["escalated"] + table["coverage"] * 500).round().eq(500).all()


def test_threshold_for_target_accuracy_handles_ties():
    conf = np.array([0.9, 0.9, 0.8, 0.8, 0.5, 0.4])
    correct = np.array([True, True, True, False, False, True])
    res = threshold_for_target_accuracy(conf, correct, target=0.75)
    # Routing conf >= 0.8 gives 3/4 = 0.75 correct; >= 0.5 gives 3/5 < 0.75.
    assert res["threshold"] == pytest.approx(0.8)
    assert res["coverage"] == pytest.approx(4 / 6)
    assert res["selective_accuracy"] == pytest.approx(0.75)
    assert res["target_reached"]
    unreachable = threshold_for_target_accuracy(conf, np.zeros(6, bool), 0.5)
    assert not unreachable["target_reached"] and unreachable["threshold"] == 1.0


def test_mcnemar_exact():
    a = np.array([True] * 10 + [False] * 2 + [True] * 5)
    b = np.array([False] * 10 + [True] * 2 + [True] * 5)
    res = mcnemar_exact(a, b)
    assert (res["only_a_correct"], res["only_b_correct"]) == (10, 2)
    assert 0.0 < res["p_value"] < 0.05
    assert mcnemar_exact(a, a)["p_value"] == 1.0


def test_bootstrap_is_deterministic_and_paired():
    rng = np.random.default_rng(3)
    y = rng.choice(list("abcd"), 300).tolist()
    good = [t if rng.random() < 0.9 else "a" for t in y]
    bad = [t if rng.random() < 0.6 else "b" for t in y]
    preds = {"good": good, "bad": bad}
    one = bootstrap_comparison(y, preds, reference="bad", n_samples=200, seed=5)
    two = bootstrap_comparison(y, preds, reference="bad", n_samples=200, seed=5)
    assert one.equals(two)
    row = one.set_index("model").loc["good"]
    assert row["accuracy_delta_vs_bad_ci_low"] > 0
    assert row["accuracy_ci_low"] <= accuracy_score(y, good) <= row["accuracy_ci_high"]


def test_predictions_frame_preserves_labels_and_orders_top_k():
    classes = ["Refund_not_showing_up", "reverted_card_payment?", "card_arrival"]
    proba = np.array([[0.2, 0.5, 0.3], [0.6, 0.1, 0.3]])
    frame = predictions_frame(
        ["x", "y"], ["reverted_card_payment?", "card_arrival"], proba, classes, k=3
    )
    assert frame.loc[0, "predicted_label"] == "reverted_card_payment?"
    assert frame.loc[1, "predicted_label"] == "Refund_not_showing_up"
    assert frame["correct"].tolist() == [True, False]
    assert frame.loc[1, "true_label_probability"] == pytest.approx(0.3)
    for _, row in frame.iterrows():
        probs = [row[f"top{j}_probability"] for j in (1, 2, 3)]
        assert probs == sorted(probs, reverse=True)
        assert row["confidence"] == row["top1_probability"]
    assert labels_fingerprint(["a", "b"]) != labels_fingerprint(["b", "a"])
