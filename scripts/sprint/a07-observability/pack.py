"""Pack the per-world result files into a few compressed tables for the repository, or unpack them again (A07).

    $PY scripts/sprint/a07-observability/pack.py            # worlds/ -> tables/  (what is committed)
    $PY scripts/sprint/a07-observability/pack.py --unpack   # tables/ -> worlds/  (then analyse.py, label_delay.py ...)

The per-world files (one per world and kind, about 8.6 MB) are what run_worlds.py writes and the analysis reads.
Packing keeps every value exactly (float64, zstd) and the file each row came from, so unpacking restores
byte-identical tables. Regenerating the worlds instead takes about 25 minutes of one core (run_all.sh).
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import obs  # noqa: E402

WORLDS = obs.RESULTS / "worlds"
TABLES = obs.RESULTS / "tables"
KINDS = ("windows", "daily", "frauds")


def pack():
    TABLES.mkdir(parents=True, exist_ok=True)
    for kind in KINDS:
        parts = []
        for f in sorted(WORLDS.glob(f"{kind}_*.parquet")):
            d = pd.read_parquet(f)
            d.insert(0, "_file", f.name)
            parts.append(d)
        pd.concat(parts, ignore_index=True).to_parquet(TABLES / f"{kind}.parquet", index=False,
                                                       compression="zstd", compression_level=19)
    extras = {f.name: json.loads(f.read_text()) for f in sorted(WORLDS.glob("*.json"))}
    (TABLES / "json_files.json").write_text(json.dumps(extras))
    for f in sorted(TABLES.iterdir()):
        print(f"{f.name}: {f.stat().st_size / 1e6:.2f} MB")


def unpack(to: Path = WORLDS):
    to.mkdir(parents=True, exist_ok=True)
    for kind in KINDS:
        t = pd.read_parquet(TABLES / f"{kind}.parquet")
        for name, d in t.groupby("_file", sort=False):
            d.drop(columns="_file").reset_index(drop=True).to_parquet(to / name, index=False)
    for name, content in json.loads((TABLES / "json_files.json").read_text()).items():
        (to / name).write_text(json.dumps(content, indent=1))
    print(f"unpacked into {to}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--unpack", action="store_true")
    p.add_argument("--to", default=None, help="unpack somewhere else (to compare with check_rerun.py)")
    a = p.parse_args()
    if a.unpack:
        unpack(Path(a.to) if a.to else WORLDS)
    else:
        pack()


if __name__ == "__main__":
    main()
