from pathlib import Path

import pytest

from banking77.config import ConfigError, load_config, parse_config


def test_repo_config_loads_with_absolute_paths(repo_config):
    root = repo_config.paths.root
    assert (root / "pyproject.toml").is_file()
    for path in (
        repo_config.paths.reports_dir,
        repo_config.paths.models_dir,
        repo_config.data.train_path,
        repo_config.data.test_path,
    ):
        assert path.is_absolute()
        assert root in path.parents


def test_repo_config_fairness_invariant(repo_config):
    """All families are tuned on one shared grid; none may override it."""
    assert set(repo_config.families) == {"tfidf_word", "tfidf_word_char", "minilm"}
    for family in repo_config.families.values():
        assert not {"C", "C_grid", "max_iter"} & set(family.params)
    assert repo_config.tuning.C_grid == tuple(sorted(repo_config.tuning.C_grid))
    assert repo_config.cv.n_splits == 5
    assert repo_config.cv.selection_metric == "macro_f1"


def test_minilm_revision_is_pinned_commit(repo_config):
    revision = repo_config.families["minilm"].params["revision"]
    assert len(revision) == 40 and all(c in "0123456789abcdef" for c in revision)


def _raw(repo_config):
    import copy

    return copy.deepcopy(repo_config.raw)


def test_family_may_not_override_tuning(repo_config):
    raw = _raw(repo_config)
    raw["families"]["minilm"]["C_grid"] = [10.0]
    with pytest.raises(ConfigError, match="shared by all families"):
        parse_config(raw, repo_config.source)


@pytest.mark.parametrize(
    ("section", "key", "value", "message"),
    [
        ("tuning", "C_grid", [], "C_grid"),
        ("tuning", "C_grid", [1.0, -1.0], "C_grid"),
        ("cv", "n_splits", 1, "n_splits"),
        ("cv", "selection_metric", "auc", "selection_metric"),
        ("inference", "escalation_target_accuracy", 1.5, "escalation_target_accuracy"),
    ],
)
def test_invalid_values_rejected(repo_config, section, key, value, message):
    raw = _raw(repo_config)
    raw[section][key] = value
    with pytest.raises(ConfigError, match=message):
        parse_config(raw, repo_config.source)


def test_unknown_family_kind_and_missing_key(repo_config):
    raw = _raw(repo_config)
    raw["families"]["minilm"]["kind"] = "transformer"
    with pytest.raises(ConfigError, match="kind"):
        parse_config(raw, repo_config.source)
    raw = _raw(repo_config)
    del raw["data"]["train_sha256"]
    with pytest.raises(ConfigError, match="train_sha256"):
        parse_config(raw, repo_config.source)


def test_missing_config_file(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.toml")


def test_output_dir_override(repo_config, tmp_path):
    other = repo_config.with_output_dirs(tmp_path / "r", tmp_path / "m")
    assert other.paths.reports_dir == (tmp_path / "r").resolve()
    assert other.paths.models_dir == (tmp_path / "m").resolve()
    assert other.data == repo_config.data
    assert repo_config.paths.reports_dir != other.paths.reports_dir
    assert Path(other.source) == Path(repo_config.source)
