"""Write the README's `some.csv`: raw PaySim-format rows to feed `make narrate INPUT=some.csv` and
`make monitor BATCH=some.csv`. The README leaves the file to the reader; this takes 1,000 legitimate and 20 fraud
rows of data/raw/synthetic.csv (seed 0), in the raw column order, labels included (both commands accept them).

Usage (from the workspace root): $PY scripts/sprint/a20-portfolio/make_sample_csv.py some.csv
"""

import sys

import pandas as pd

from fraud_detection import config


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "some.csv"
    raw = pd.read_csv(config.RAW_DIR / "synthetic.csv")
    legit = raw[raw[config.TARGET] == 0].sample(1000, random_state=0)
    fraud = raw[raw[config.TARGET] == 1].sample(20, random_state=0)
    sample = pd.concat([legit, fraud]).sort_index()
    sample.to_csv(out, index=False)
    print(f"wrote {len(sample):,} rows ({int(sample[config.TARGET].sum())} fraud) to {out}")


if __name__ == "__main__":
    main()
