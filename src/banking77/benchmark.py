"""Inference latency and resource benchmark.

Every model is measured in a *fresh Python subprocess* so that load time and
peak memory are not contaminated by other models. All timings are end to end
through ``IntentClassifier.predict`` (input validation, featurization including
MiniLM encoding, classification, top-k and escalation).

These are measurements on the machine that ran them, not production SLAs.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from banking77.config import Config, load_config
from banking77.data import load_test
from banking77.reporting import environment_info, read_json, write_csv, write_json


def _memory_mb() -> dict[str, float | None]:
    """Current and peak resident memory of *this* process (Linux only, else None).

    ``resource.getrusage().ru_maxrss`` is not used: on Linux it survives
    fork+exec, so a child would report its parent's high-water mark.
    ``VmHWM`` in /proc belongs to the process's own address space and resets on exec.
    """
    status = Path("/proc/self/status")
    if not status.is_file():
        return {"rss_mb": None, "peak_rss_mb": None}
    values = {}
    for line in status.read_text().splitlines():
        key, _, rest = line.partition(":")
        if key in {"VmRSS", "VmHWM"}:
            values[key] = int(rest.split()[0]) / 1024  # kB -> MiB
    return {"rss_mb": values.get("VmRSS"), "peak_rss_mb": values.get("VmHWM")}


def _dir_size_mb(path: Path) -> float:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / (1024 * 1024)


def _percentiles(values_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(values_ms)
    return {
        "mean_ms": float(arr.mean()),
        "p50_ms": float(np.percentile(arr, 50)),
        "p90_ms": float(np.percentile(arr, 90)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "max_ms": float(arr.max()),
    }


def benchmark_bundle(config: Config, bundle: Path) -> dict[str, Any]:
    from banking77.inference import IntentClassifier

    bc = config.benchmark
    texts = load_test(config).texts  # inputs only; labels are not used here
    rng = np.random.default_rng(bc.seed)

    memory_before = _memory_mb()
    start = time.perf_counter()
    clf = IntentClassifier.load(bundle)
    load_seconds = time.perf_counter() - start
    memory_after_load = _memory_mb()

    for text in rng.choice(texts, size=bc.warmup_runs, replace=True):
        clf.predict_one(str(text))

    single = []
    for text in rng.choice(texts, size=bc.single_message_runs, replace=True):
        t0 = time.perf_counter_ns()
        clf.predict_one(str(text))
        single.append((time.perf_counter_ns() - t0) / 1e6)

    batches = []
    for size in bc.batch_sizes:
        runs = []
        for _ in range(bc.batch_repeats):
            batch = [str(t) for t in rng.choice(texts, size=size, replace=True)]
            t0 = time.perf_counter()
            clf.predict(batch)
            runs.append(time.perf_counter() - t0)
        median = float(np.median(runs))
        batches.append(
            {
                "batch_size": size,
                "repeats": bc.batch_repeats,
                "median_seconds": median,
                "messages_per_second": size / median,
                "median_ms_per_message": 1000 * median / size,
            }
        )

    return {
        "family": clf.metadata["family"],
        "bundle_size_mb": _dir_size_mb(bundle),
        "load_seconds_including_integrity_check": load_seconds,
        "rss_mb_before_load": memory_before["rss_mb"],
        "rss_mb_after_load": memory_after_load["rss_mb"],
        "peak_rss_mb": _memory_mb()["peak_rss_mb"],
        "single_message": {
            "runs": bc.single_message_runs,
            "warmup_runs": bc.warmup_runs,
            **_percentiles(single),
        },
        "batch": batches,
    }


def run_benchmarks(config: Config, families: list[str] | None = None) -> dict[str, Any]:
    names = families or list(config.families)
    out = config.paths.reports_dir / "benchmark"
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    for name in names:
        bundle = config.paths.models_dir / name
        target = out / f"raw_{name}.json"
        cmd = [
            sys.executable,
            "-m",
            "banking77.benchmark",
            "--config",
            str(config.source),
            "--bundle",
            str(bundle),
            "--out",
            str(target),
        ]
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        subprocess.run(cmd, check=True, env=env)
        results[name] = read_json(target)
        target.unlink()
    summary = {
        "note": (
            "Measured end to end through IntentClassifier.predict on this machine, one fresh "
            "process per model, CPU only. Not a production latency guarantee."
        ),
        "environment": environment_info(config.paths.root),
        "models": results,
    }
    write_json(out / "latency.json", summary)
    rows = []
    for name, r in results.items():
        row = {
            "model": name,
            "bundle_size_mb": r["bundle_size_mb"],
            "load_seconds": r["load_seconds_including_integrity_check"],
            "peak_rss_mb": r["peak_rss_mb"],
            **{f"single_{k}": v for k, v in r["single_message"].items() if k.endswith("_ms")},
        }
        for b in r["batch"]:
            row[f"batch{b['batch_size']}_messages_per_second"] = b["messages_per_second"]
        rows.append(row)
    import pandas as pd

    write_csv(out / "latency.csv", pd.DataFrame(rows))
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Benchmark one model bundle (internal).")
    parser.add_argument("--config", required=True)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    result = benchmark_bundle(load_config(args.config), args.bundle)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
