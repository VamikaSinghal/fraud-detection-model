"""Load the raw CSV, drop leakage, and write stratified train/val/test splits."""

import pandas as pd
from sklearn.model_selection import train_test_split

from fraud_detection import config


def load_raw(path=config.RAW_CSV) -> pd.DataFrame:
    """Read the PaySim CSV with memory-friendly dtypes."""
    dtypes = {
        "step": "int32",
        "type": "category",
        "amount": "float64",
        "oldbalanceOrg": "float64",
        "newbalanceOrig": "float64",
        "oldbalanceDest": "float64",
        "newbalanceDest": "float64",
        "isFraud": "int8",
        "isFlaggedFraud": "int8",
    }
    return pd.read_csv(path, dtype=dtypes)


def split(df: pd.DataFrame, seed: int = config.SEED):
    """Stratified 70/15/15 split on the target."""
    train, rest = train_test_split(
        df, test_size=config.VAL_FRAC + config.TEST_FRAC, stratify=df[config.TARGET], random_state=seed
    )
    val_share = config.VAL_FRAC / (config.VAL_FRAC + config.TEST_FRAC)
    val, test = train_test_split(
        rest, test_size=1 - val_share, stratify=rest[config.TARGET], random_state=seed
    )
    return train, val, test


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", default=str(config.RAW_CSV), help="raw PaySim-format CSV")
    p.add_argument("--no-history", action="store_true", help="skip account-history features")
    a = p.parse_args()
    df = load_raw(a.input)
    from fraud_detection.schema import validate_or_raise

    validate_or_raise(df, require_label=True)
    df = df.drop(columns=config.LEAKAGE_COLS)
    if not a.no_history:
        from fraud_detection.sequence import add_account_history

        df = add_account_history(df)  # on the full time-ordered data, before splitting
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in zip(("train", "val", "test"), split(df), strict=False):
        part.to_parquet(config.PROCESSED_DIR / f"{name}.parquet", index=False)
        print(f"{name}: {len(part):,} rows, fraud rate {part[config.TARGET].mean():.4%}")


if __name__ == "__main__":
    main()
