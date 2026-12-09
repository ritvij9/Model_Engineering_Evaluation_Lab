"""Command-line interface: ``banking77 <command>`` (or ``python -m banking77``)."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from banking77.config import load_config


def _families(value: str | None) -> list[str] | None:
    return [v.strip() for v in value.split(",") if v.strip()] if value else None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="banking77", description=__doc__)
    parser.add_argument(
        "--config", default=None, help="TOML config (default: $BANKING77_CONFIG or configs/v2.toml)"
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=None,
        help="Override reports directory (e.g. for a reproducibility re-run)",
    )
    parser.add_argument("--models-dir", type=Path, default=None, help="Override models directory")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    d = sub.add_parser("download", help="Download BANKING77 CSVs and verify SHA-256")
    d.add_argument("--force", action="store_true")
    sub.add_parser("validate-data", help="Run all dataset integrity checks")
    for name, text in (
        ("tune", "Cross-validated hyperparameter selection (training set only)"),
        ("train", "Refit selected configurations on the full training set"),
        ("evaluate", "Score saved models on the official test set (secondary)"),
        ("analyze", "Error analysis, calibration and coverage"),
        ("benchmark", "Latency and resource benchmark"),
    ):
        p = sub.add_parser(name, help=text)
        p.add_argument("--families", default=None, help="Comma-separated subset of families")
    ss = sub.add_parser("seed-sensitivity", help="Repeat CV selection with other fold seeds")
    ss.add_argument("--seeds", default="1,2", help="Comma-separated CV seeds (default: 1,2)")
    sub.add_parser("report", help="Render reports/v2/RESULTS.md")
    a = sub.add_parser(
        "all", help="validate-data, tune, train, evaluate, analyze, benchmark, report"
    )
    a.add_argument("--skip-benchmark", action="store_true")

    pr = sub.add_parser("predict", help="Predict intents for texts")
    pr.add_argument("texts", nargs="*", help="Texts to classify (or use --file)")
    pr.add_argument("--model", default=None, help="Bundle directory (default: CV champion)")
    pr.add_argument("--file", type=Path, default=None, help="UTF-8 file, one message per line")
    pr.add_argument("--top-k", type=int, default=None)
    pr.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Escalation threshold override (default: value stored in the bundle)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    config = load_config(args.config).with_output_dirs(args.reports_dir, args.models_dir)

    from banking77 import stages

    def dump(obj: object) -> None:
        print(json.dumps(obj, indent=2, default=str))

    cmd = args.command
    if cmd == "download":
        from banking77.data import download_dataset

        dump({k: str(v) for k, v in download_dataset(config, force=args.force).items()})
    elif cmd == "validate-data":
        from banking77.data import validate_dataset

        dump(validate_dataset(config))
    elif cmd == "tune":
        sel = stages.tune(config, _families(args.families))
        dump(
            {
                "champion": sel["champion"],
                "families": {
                    k: {"C": v["C"], "cv_mean_macro_f1": v["cv_mean_macro_f1"]}
                    for k, v in sel["families"].items()
                },
            }
        )
    elif cmd == "train":
        dump(stages.train_final(config, _families(args.families)))
    elif cmd == "evaluate":
        res = stages.evaluate_test(config, _families(args.families))
        dump(
            {
                k: {"accuracy": v["accuracy"], "macro_f1": v["macro_f1"]}
                for k, v in res["models"].items()
            }
        )
    elif cmd == "analyze":
        stages.analyze(config, _families(args.families))
        print(f"Wrote {config.paths.reports_dir / 'analysis'}")
    elif cmd == "benchmark":
        from banking77.benchmark import run_benchmarks

        res = run_benchmarks(config, _families(args.families))
        dump({k: v["single_message"] for k, v in res["models"].items()})
    elif cmd == "seed-sensitivity":
        seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
        res = stages.seed_sensitivity(config, seeds)
        dump({"champion_stable": res["champion_stable"], "summary": res["summary"]})
    elif cmd == "report":
        from banking77.report import write_report

        print(f"Wrote {write_report(config)}")
    elif cmd == "all":
        from banking77.benchmark import run_benchmarks
        from banking77.data import validate_dataset
        from banking77.report import write_report

        validate_dataset(config)
        stages.tune(config)
        stages.train_final(config)
        stages.evaluate_test(config)
        stages.analyze(config)
        if not args.skip_benchmark:
            run_benchmarks(config)
        print(f"Wrote {write_report(config)}")
    elif cmd == "predict":
        from banking77.inference import IntentClassifier
        from banking77.reporting import read_json

        texts = list(args.texts)
        if args.file:
            texts += [ln for ln in args.file.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not texts:
            print("No texts given", file=sys.stderr)
            return 2
        model = args.model
        if model is None:
            champion = read_json(config.paths.reports_dir / "models.json")["champion"]
            model = config.paths.models_dir / champion
        clf = IntentClassifier.load(model, threshold=args.threshold, top_k=args.top_k)
        dump([p.to_dict() for p in clf.predict(texts)])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
