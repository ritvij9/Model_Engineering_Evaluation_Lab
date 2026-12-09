import pandas as pd
import pytest

from banking77.data import (
    DataValidationError,
    canonical_labels,
    download_file,
    load_split,
    load_test,
    load_train,
    normalize_text,
    overlap_report,
    sha256_file,
    validate_dataset,
    validate_frame,
)
from tests.conftest import REPO_ROOT, synthetic_frame

LABELS = canonical_labels()


def test_canonical_labels_are_the_original_77():
    assert len(LABELS) == 77 == len(set(LABELS))
    # Dataset quirks must be preserved exactly, not "cleaned".
    assert "Refund_not_showing_up" in LABELS
    assert "reverted_card_payment?" in LABELS
    assert "refund_not_showing_up" not in LABELS


def _validate(frame, **kw):
    args = {
        "text_column": "text",
        "label_column": "category",
        "expected_rows": None,
        "labels": LABELS,
        "name": "t",
    }
    args.update(kw)
    return validate_frame(frame, **args)


def test_validate_frame_happy_path_renames_columns():
    frame = synthetic_frame(2, seed=0)
    out = _validate(frame, expected_rows=len(frame))
    assert list(out.columns) == ["text", "label"]
    assert set(out["label"]) == set(LABELS)


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda f: f.drop(columns=["category"]), "missing columns"),
        (lambda f: f.assign(text=[None, *f["text"].tolist()[1:]]), "missing values"),
        (lambda f: f.assign(text=["   ", *f["text"].tolist()[1:]]), "whitespace"),
        (
            lambda f: f.assign(category=["not_a_label", *f["category"].tolist()[1:]]),
            "not in the BANKING77 label set",
        ),
        (lambda f: f[f["category"] != "Refund_not_showing_up"], "have no examples"),
    ],
)
def test_validate_frame_rejects_bad_data(mutate, message):
    with pytest.raises(DataValidationError, match=message):
        _validate(mutate(synthetic_frame(2, seed=0)))


def test_validate_frame_rejects_wrong_row_count():
    frame = synthetic_frame(2, seed=0)
    with pytest.raises(DataValidationError, match="expected"):
        _validate(frame, expected_rows=len(frame) + 1)


def test_load_split_checksum_and_missing_file(project, tmp_path):
    d = project.data
    with pytest.raises(DataValidationError, match="SHA-256 mismatch"):
        load_split(d.train_path, d, expected_sha256="0" * 64, expected_rows=None, name="train")
    with pytest.raises(DataValidationError, match="banking77 download"):
        load_split(tmp_path / "absent.csv", d, expected_sha256=None, expected_rows=None, name="x")


def test_load_split_keeps_na_like_text_as_text(project, tmp_path):
    frame = synthetic_frame(2, seed=0)
    frame.loc[0, "text"] = "NA"
    frame.loc[1, "text"] = "null"
    path = tmp_path / "na.csv"
    frame.to_csv(path, index=False)
    ds = load_split(path, project.data, expected_sha256=None, expected_rows=None, name="na")
    assert ds.texts[0] == "NA" and ds.texts[1] == "null"


def test_overlap_report_counts(project):
    train, test = load_train(project), load_test(project)
    report = overlap_report(train, test)
    assert report["exact_test_rows_seen_in_train"] >= 0
    assert normalize_text("  Hello,   World!? ") == "hello world"


def test_download_file_verifies_checksum(tmp_path):
    src = tmp_path / "src.csv"
    src.write_text("text,category\nhi,x\n", encoding="utf-8")
    good = sha256_file(src)
    dest = download_file(src.as_uri(), tmp_path / "out" / "copy.csv", good)
    assert sha256_file(dest) == good
    with pytest.raises(DataValidationError, match="Checksum mismatch"):
        download_file(src.as_uri(), tmp_path / "out" / "bad.csv", "0" * 64)
    assert not (tmp_path / "out" / "bad.csv").exists()
    assert not list((tmp_path / "out").glob("*.part"))


@pytest.mark.data
def test_real_dataset_integrity(repo_config):
    if not repo_config.data.train_path.is_file():
        pytest.skip("BANKING77 CSVs not downloaded (run `banking77 download`)")
    summary = validate_dataset(repo_config)
    assert summary["train"]["rows"] == 10003
    assert summary["test"]["rows"] == 3080
    assert summary["n_labels"] == 77
    assert summary["labels_identical_across_splits"]
    overlap = summary["overlap"]
    assert overlap["exact_test_rows_seen_in_train"] == 0
    assert overlap["exact_texts_with_conflicting_labels"] == 0
    assert overlap["normalized_texts_with_conflicting_labels"] == 0
    train = pd.read_csv(REPO_ROOT / "data" / "raw" / "train.csv", keep_default_na=False)
    assert sorted(set(train["category"])) == sorted(LABELS)
