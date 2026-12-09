"""Typed, validated experiment configuration loaded from TOML."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_CONFIG = Path("configs/v2.toml")
FAMILY_KINDS = {"tfidf", "embedding"}
# Keys a family section may never set: they belong to the shared tuning protocol.
FORBIDDEN_FAMILY_KEYS = {"C", "C_grid", "max_iter", "n_splits", "cv"}


class ConfigError(ValueError):
    """Raised when the configuration is invalid."""


@dataclass(frozen=True)
class Paths:
    root: Path
    reports_dir: Path
    models_dir: Path
    cache_dir: Path
    v1_test_summary: Path


@dataclass(frozen=True)
class DataConfig:
    train_path: Path
    test_path: Path
    text_column: str
    label_column: str
    train_url: str
    test_url: str
    train_sha256: str
    test_sha256: str
    train_rows: int
    test_rows: int


@dataclass(frozen=True)
class CVConfig:
    n_splits: int
    seed: int
    selection_metric: str
    n_jobs: int


@dataclass(frozen=True)
class TuningConfig:
    C_grid: tuple[float, ...]
    max_iter: int


@dataclass(frozen=True)
class FamilyConfig:
    name: str
    kind: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class InferenceConfig:
    top_k: int
    escalation_target_accuracy: float


@dataclass(frozen=True)
class EvaluationConfig:
    bootstrap_samples: int
    bootstrap_seed: int
    calibration_bins: int
    coverage_thresholds: tuple[float, ...]
    error_examples_per_pair: int


@dataclass(frozen=True)
class BenchmarkConfig:
    single_message_runs: int
    warmup_runs: int
    batch_sizes: tuple[int, ...]
    batch_repeats: int
    seed: int


@dataclass(frozen=True)
class Config:
    source: Path
    seed: int
    paths: Paths
    data: DataConfig
    cv: CVConfig
    tuning: TuningConfig
    families: dict[str, FamilyConfig]
    inference: InferenceConfig
    evaluation: EvaluationConfig
    benchmark: BenchmarkConfig
    raw: dict[str, Any]

    def with_output_dirs(self, reports_dir: Path | None, models_dir: Path | None) -> Config:
        """Return a copy writing to other directories (used for reproducibility re-runs)."""
        paths = Paths(
            root=self.paths.root,
            reports_dir=Path(reports_dir).resolve() if reports_dir else self.paths.reports_dir,
            models_dir=Path(models_dir).resolve() if models_dir else self.paths.models_dir,
            cache_dir=self.paths.cache_dir,
            v1_test_summary=self.paths.v1_test_summary,
        )
        return Config(**{**self.__dict__, "paths": paths})


def _require(section: dict[str, Any], key: str, where: str) -> Any:
    if key not in section:
        raise ConfigError(f"Missing required key '{key}' in [{where}]")
    return section[key]


def resolve_config_path(path: str | os.PathLike[str] | None = None) -> Path:
    if path is None:
        path = os.environ.get("BANKING77_CONFIG", DEFAULT_CONFIG)
    resolved = Path(path).expanduser().resolve()
    if not resolved.is_file():
        raise ConfigError(f"Config file not found: {resolved}")
    return resolved


def load_config(path: str | os.PathLike[str] | None = None) -> Config:
    source = resolve_config_path(path)
    with source.open("rb") as handle:
        raw = tomllib.load(handle)
    return parse_config(raw, source)


def parse_config(raw: dict[str, Any], source: Path) -> Config:
    paths_raw = _require(raw, "paths", "root")
    root = (source.parent / _require(paths_raw, "root", "paths")).resolve()

    def rooted(value: str) -> Path:
        return (root / value).resolve()

    paths = Paths(
        root=root,
        reports_dir=rooted(_require(paths_raw, "reports_dir", "paths")),
        models_dir=rooted(_require(paths_raw, "models_dir", "paths")),
        cache_dir=rooted(_require(paths_raw, "cache_dir", "paths")),
        v1_test_summary=rooted(_require(paths_raw, "v1_test_summary", "paths")),
    )

    d = _require(raw, "data", "root")
    data = DataConfig(
        train_path=rooted(_require(d, "train_path", "data")),
        test_path=rooted(_require(d, "test_path", "data")),
        text_column=_require(d, "text_column", "data"),
        label_column=_require(d, "label_column", "data"),
        train_url=_require(d, "train_url", "data"),
        test_url=_require(d, "test_url", "data"),
        train_sha256=_require(d, "train_sha256", "data").lower(),
        test_sha256=_require(d, "test_sha256", "data").lower(),
        train_rows=int(_require(d, "train_rows", "data")),
        test_rows=int(_require(d, "test_rows", "data")),
    )

    c = _require(raw, "cv", "root")
    cv = CVConfig(
        n_splits=int(_require(c, "n_splits", "cv")),
        seed=int(_require(c, "seed", "cv")),
        selection_metric=_require(c, "selection_metric", "cv"),
        n_jobs=int(c.get("n_jobs", 1)),
    )
    if cv.n_splits < 2:
        raise ConfigError("cv.n_splits must be >= 2")
    if cv.selection_metric not in {"macro_f1", "accuracy"}:
        raise ConfigError("cv.selection_metric must be 'macro_f1' or 'accuracy'")

    t = _require(raw, "tuning", "root")
    grid = tuple(float(v) for v in _require(t, "C_grid", "tuning"))
    if not grid or any(v <= 0 for v in grid) or len(set(grid)) != len(grid):
        raise ConfigError("tuning.C_grid must be non-empty, positive and unique")
    tuning = TuningConfig(
        C_grid=tuple(sorted(grid)), max_iter=int(_require(t, "max_iter", "tuning"))
    )

    families: dict[str, FamilyConfig] = {}
    for name, section in _require(raw, "families", "root").items():
        kind = _require(section, "kind", f"families.{name}")
        if kind not in FAMILY_KINDS:
            raise ConfigError(f"families.{name}.kind must be one of {sorted(FAMILY_KINDS)}")
        bad = FORBIDDEN_FAMILY_KEYS & set(section)
        if bad:
            raise ConfigError(
                f"families.{name} sets {sorted(bad)}; tuning settings are shared by all "
                "families to keep the comparison fair"
            )
        if kind == "embedding":
            for key in ("model_id", "revision"):
                _require(section, key, f"families.{name}")
        params = {k: v for k, v in section.items() if k != "kind"}
        families[name] = FamilyConfig(name=name, kind=kind, params=params)
    if not families:
        raise ConfigError("At least one model family is required")

    i = _require(raw, "inference", "root")
    inference = InferenceConfig(
        top_k=int(_require(i, "top_k", "inference")),
        escalation_target_accuracy=float(_require(i, "escalation_target_accuracy", "inference")),
    )
    if not 0.0 < inference.escalation_target_accuracy <= 1.0:
        raise ConfigError("inference.escalation_target_accuracy must be in (0, 1]")

    e = _require(raw, "evaluation", "root")
    evaluation = EvaluationConfig(
        bootstrap_samples=int(_require(e, "bootstrap_samples", "evaluation")),
        bootstrap_seed=int(_require(e, "bootstrap_seed", "evaluation")),
        calibration_bins=int(_require(e, "calibration_bins", "evaluation")),
        coverage_thresholds=tuple(
            float(v) for v in _require(e, "coverage_thresholds", "evaluation")
        ),
        error_examples_per_pair=int(_require(e, "error_examples_per_pair", "evaluation")),
    )

    b = _require(raw, "benchmark", "root")
    benchmark = BenchmarkConfig(
        single_message_runs=int(_require(b, "single_message_runs", "benchmark")),
        warmup_runs=int(_require(b, "warmup_runs", "benchmark")),
        batch_sizes=tuple(int(v) for v in _require(b, "batch_sizes", "benchmark")),
        batch_repeats=int(_require(b, "batch_repeats", "benchmark")),
        seed=int(_require(b, "seed", "benchmark")),
    )

    return Config(
        source=source,
        seed=int(_require(raw, "seed", "root")),
        paths=paths,
        data=data,
        cv=cv,
        tuning=tuning,
        families=families,
        inference=inference,
        evaluation=evaluation,
        benchmark=benchmark,
        raw=raw,
    )
