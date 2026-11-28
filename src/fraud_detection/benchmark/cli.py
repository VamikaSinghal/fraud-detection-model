"""fraud-benchmark: list | download | run | report.

    uv run fraud-benchmark list                                    datasets, nature, access, availability
    uv run fraud-benchmark download ulb_creditcard baf_base        open downloads, checksum-locked
    uv run fraud-benchmark run benchmarks/configs/benchmark.toml   every experiment, results + manifest
    uv run fraud-benchmark report benchmarks/configs/benchmark.toml
"""

import argparse
from pathlib import Path

from fraud_detection import config


def _results_dir(cfg_path) -> Path:
    from fraud_detection.benchmark.runner import RESULTS_DIR, load_config

    cfg = load_config(cfg_path)
    p = Path(cfg.get("results_dir", RESULTS_DIR / cfg["name"]))
    return p if p.is_absolute() else config.ROOT / p


def main(argv=None):
    p = argparse.ArgumentParser(prog="fraud-benchmark", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    d = sub.add_parser("download")
    d.add_argument("keys", nargs="*", help="default: every open-download dataset")
    d.add_argument("--force", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("config", nargs="?", default="benchmarks/configs/benchmark.toml")
    r.add_argument("--refreeze", action="store_true", help="accept changed test sets (say why in the commit)")
    r.add_argument("--only", nargs="*", help="restrict to these datasets")
    r.add_argument("--no-report", action="store_true")
    rep = sub.add_parser("report")
    rep.add_argument("config", nargs="?", default="benchmarks/configs/benchmark.toml")
    a = p.parse_args(argv)

    if a.cmd == "list":
        from fraud_detection.benchmark.registry import REGISTRY

        print(f"{'dataset':18s} {'nature':20s} {'access':18s} available")
        for k, s in REGISTRY.items():
            print(f"{k:18s} {s.nature:20s} {s.access:18s} {'yes' if s.available() else 'no'}")
    elif a.cmd == "download":
        from fraud_detection.benchmark import loaders
        from fraud_detection.benchmark.registry import REGISTRY

        keys = a.keys or [k for k, s in REGISTRY.items() if s.access == "open-download"]
        for k in keys:
            try:
                print(k, loaders.download(k, force=a.force))
            except loaders.DatasetUnavailable as e:
                print(f"{k}: {e}")
    elif a.cmd == "run":
        from fraud_detection.benchmark import report, runner

        out = runner.run(a.config, refreeze=a.refreeze, only=a.only)
        if not a.no_report:
            for f in report.write_all(out):
                print(f"wrote {f.relative_to(config.ROOT)}")
    elif a.cmd == "report":
        from fraud_detection.benchmark import report

        for f in report.write_all(_results_dir(a.config)):
            print(f"wrote {f.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
