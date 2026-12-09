import json

import pytest

from banking77 import stages
from banking77.cli import main


def test_validate_data_command(tfidf_project, capsys):
    assert main(["--config", str(tfidf_project.source), "validate-data"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["n_labels"] == 77
    assert out["labels_identical_across_splits"] is True


def test_tune_train_predict_commands(tfidf_project, capsys, tmp_path):
    cfg = str(tfidf_project.source)
    assert main(["--config", cfg, "tune"]) == 0
    assert main(["--config", cfg, "train"]) == 0
    capsys.readouterr()
    messages = tmp_path / "messages.txt"
    messages.write_text("where is my card arrival\n\nrefund showing up\n", encoding="utf-8")
    assert (
        main(
            [
                "--config",
                cfg,
                "predict",
                "card arrival question",
                "--file",
                str(messages),
                "--top-k",
                "2",
                "--threshold",
                "0.99",
            ]
        )
        == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert len(out) == 3  # blank line skipped
    for item in out:
        assert len(item["top_k"]) == 2
        assert item["threshold"] == 0.99
        assert item["escalate"] == (item["confidence"] < 0.99)


def test_predict_without_texts_fails(tfidf_project, capsys):
    stages.tune(tfidf_project)
    stages.train_final(tfidf_project)
    assert main(["--config", str(tfidf_project.source), "predict"]) == 2


def test_unknown_family_errors(tfidf_project):
    with pytest.raises(ValueError, match="Unknown families"):
        main(["--config", str(tfidf_project.source), "tune", "--families", "bogus"])
