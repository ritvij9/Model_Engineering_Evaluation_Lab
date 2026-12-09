import numpy as np
import pytest

from banking77.splits import assert_valid_folds, folds_fingerprint, make_folds
from tests.conftest import synthetic_frame


@pytest.fixture
def labels():
    return synthetic_frame(10, seed=3)["category"].tolist()


def test_folds_partition_and_are_disjoint(labels):
    folds = make_folds(labels, n_splits=5, seed=42)
    assert len(folds) == 5
    all_val = np.concatenate([va for _, va in folds])
    assert sorted(all_val.tolist()) == list(range(len(labels)))
    for tr, va in folds:
        assert not set(tr) & set(va)


def test_folds_are_stratified(labels):
    y = np.asarray(labels)
    for _, va in make_folds(labels, n_splits=5, seed=42):
        counts = {label: int(np.sum(y[va] == label)) for label in set(labels)}
        # 10 examples per label over 5 folds -> exactly 2 per label per fold.
        assert set(counts.values()) == {2}


def test_folds_are_deterministic_and_seed_dependent(labels):
    a = folds_fingerprint(make_folds(labels, 5, 42))
    b = folds_fingerprint(make_folds(labels, 5, 42))
    c = folds_fingerprint(make_folds(labels, 5, 7))
    assert a == b
    assert a != c


def test_assert_valid_folds_detects_leakage():
    bad = [(np.array([0, 1, 2]), np.array([2, 3])), (np.array([3]), np.array([0, 1]))]
    with pytest.raises(AssertionError):
        assert_valid_folds(bad, 4)
