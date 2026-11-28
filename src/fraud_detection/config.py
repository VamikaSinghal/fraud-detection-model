"""Paths, seeds and tunable constants shared across the pipeline."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
FIGURES_DIR = ROOT / "reports" / "figures"
RESULTS_PATH = ROOT / "reports" / "results.md"

RAW_CSV = RAW_DIR / "PS_20174392719_1491204439457_log.csv"

TARGET = "isFraud"
LEAKAGE_COLS = ["isFlaggedFraud"]
ID_COLS = ["nameOrig", "nameDest"]

SEED = 42
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.15, 0.15

# Business cost of each error type, used for threshold tuning.
COST_FALSE_NEGATIVE = 10.0
COST_FALSE_POSITIVE = 1.0


def data_source() -> str:
    """Which data the current artifacts were produced from; stamped on every report."""
    if RAW_CSV.exists():
        return "PaySim (Kaggle ealaxi/paysim1)"
    return "synthetic PaySim-shaped data from `fraud_detection.synth`; numbers are not a benchmark"


def under_root(*parts: str) -> Path:
    """ROOT joined with `parts`, looked up when called. A module constant such as `X_PATH = config.ROOT / "a.md"` is
    computed once, at import, so pointing ROOT somewhere else afterwards (as the tests do) does not move it; this
    does."""
    return ROOT.joinpath(*parts)


def shown(path) -> str:
    """`path` relative to ROOT for "wrote ..." messages, or as given when it lies outside ROOT."""
    path = Path(path)
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)
