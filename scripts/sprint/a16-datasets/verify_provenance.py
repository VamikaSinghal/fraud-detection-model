"""Provenance checks for the two open copies added on this branch (standard library only; reads untrusted files).

For each archive in data/benchmarks/{paysim_mirror,elliptic}/ it records the archive SHA-256 and, streamed from the
archive without extracting anything, every member's size and SHA-256 (plus the blob SHA-1 that a Hugging Face
repository reports for small files). It compares them with:

- the original publisher's byte counts and licences, from Kaggle's public dataset metadata (no account needed);
- independent re-uploads on Hugging Face (LFS SHA-256 or blob SHA-1, from the public API);
- the counts the publishers state (Elliptic: nodes, edges, classes, time steps) or that the literature reports (PaySim).

It reads every row of paysim.csv, including steps 355-743, which paysim_vs_generator.py reserves as a holdout that no
model scores. The PaySim label statistics here (amount == oldbalanceOrg, isFlaggedFraud, merchant balances) therefore
include the holdout: it is unscored, not unexamined.

    python3 -I scripts/sprint/a16-datasets/verify_provenance.py   # writes experiments/results/a16-datasets/
"""

import csv
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "benchmarks"
OUT = ROOT / "experiments" / "results" / "a16-datasets" / "provenance_checks.json"
UA = {"User-Agent": "fraud-detection-research-metadata-check"}

KAGGLE = {"paysim_mirror": "ealaxi/paysim1", "elliptic": "ellipticco/elliptic-data-set"}
HF_COPIES = {"paysim.csv": ["theman10/paysim"],
             "elliptic_txs_features.csv": ["SuodhanJ6/elliptic_txs_features", "yhoma/elliptic-bitcoin-dataset"],
             "elliptic_txs_classes.csv": ["SuodhanJ6/elliptic_txs_classes", "yhoma/elliptic-bitcoin-dataset"],
             "elliptic_txs_edgelist.csv": ["SuodhanJ6/elliptic_txs_edgelist", "yhoma/elliptic-bitcoin-dataset"]}
PUBLISHED = {  # what the publishers (Elliptic: Kaggle description) or the literature (PaySim) state
    "elliptic": {"transactions": 203_769, "edges": 234_355, "illicit": 4_545, "licit": 42_019, "time_steps": 49,
                 "features_with_time_step": 166},
    "paysim_mirror": {"rows": 6_362_620, "frauds": 8_213, "steps": 744},
}


def _json(url: str):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:  # noqa: S310
        return json.load(r)


def kaggle_meta(ref: str) -> dict:
    try:
        d = _json(f"https://www.kaggle.com/api/v1/datasets/view/{ref}")
        return {"ref": ref, "total_bytes": d.get("totalBytesNullable"), "license": d.get("licenseNameNullable"),
                "last_updated": d.get("lastUpdated")}
    except Exception as e:  # noqa: BLE001 - metadata is evidence, not a requirement
        return {"ref": ref, "error": f"{type(e).__name__}: {e}"}


def hf_files(repo: str) -> dict:
    try:
        tree = _json(f"https://huggingface.co/api/datasets/{repo}/tree/main?recursive=true")
        return {x["path"]: {"bytes": x.get("size"), "lfs_sha256": (x.get("lfs") or {}).get("oid"),
                            "blob_oid": x.get("oid")} for x in tree if x.get("type") == "file"}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def member_hashes(zf: zipfile.ZipFile, name: str) -> dict:
    info = zf.getinfo(name)
    s256, blob = hashlib.sha256(), hashlib.sha1(f"blob {info.file_size}\0".encode())  # noqa: S324 - content id
    with zf.open(name) as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            s256.update(chunk)
            blob.update(chunk)
    return {"bytes": info.file_size, "crc32": f"{info.CRC:08x}", "sha256": s256.hexdigest(),
            "blob_sha1": blob.hexdigest()}


def count_paysim(zf: zipfile.ZipFile) -> dict:
    """Counts the literature reports, and the checks behind the documented artefacts (balance columns, the
    isFlaggedFraud rule, merchant balances)."""
    rows = frauds = flagged = 0
    types, fraud_types, steps, c = Counter(), Counter(), set(), Counter()
    with zf.open("paysim.csv") as f:
        reader = csv.reader(io.TextIOWrapper(f, encoding="ascii", newline=""))
        header = next(reader)
        for r in reader:
            rows += 1
            types[r[1]] += 1
            steps.add(int(r[0]))
            fraud, flag, amount, old_o = r[9] == "1", r[10] == "1", float(r[2]), float(r[4])
            tc = r[1] in ("TRANSFER", "CASH_OUT")
            if fraud:
                frauds += 1
                fraud_types[r[1]] += 1
            flagged += flag
            c["transfer_over_200k"] += r[1] == "TRANSFER" and amount > 200_000
            c["flagged_and_transfer_over_200k"] += flag and r[1] == "TRANSFER" and amount > 200_000
            c["flagged_and_fraud"] += flag and fraud
            c["fraud_transfer_over_200k"] += fraud and r[1] == "TRANSFER" and amount > 200_000
            c["fraud_amount_eq_oldbalance"] += fraud and amount == old_o
            c["legit_tc"] += tc and not fraud
            c["legit_tc_amount_eq_oldbalance"] += tc and not fraud and amount == old_o
            if r[6].startswith("M"):
                c["merchant_dest_rows"] += 1
                c["merchant_dest_both_balances_zero"] += float(r[7]) == 0 and float(r[8]) == 0
    return {"header": header, "rows": rows, "frauds": frauds, "flagged": flagged, "types": dict(types),
            "fraud_types": dict(fraud_types), "steps": len(steps), "step_min": min(steps), "step_max": max(steps),
            "checks": dict(c)}


def count_elliptic(d: Path) -> dict:
    with zipfile.ZipFile(d / "elliptic_txs_features.csv.zip") as zf, zf.open("elliptic_txs_features.csv") as f:
        widths, steps, n = Counter(), Counter(), 0
        for r in csv.reader(io.TextIOWrapper(f, encoding="ascii", newline="")):
            n += 1
            widths[len(r)] += 1
            steps[int(float(r[1]))] += 1
    with zipfile.ZipFile(d / "elliptic_txs_classes.csv.zip") as zf, zf.open("elliptic_txs_classes.csv") as f:
        rows = list(csv.reader(io.TextIOWrapper(f, encoding="ascii", newline="")))
    classes = Counter(r[1] for r in rows[1:])
    with zipfile.ZipFile(d / "elliptic_txs_edgelist.csv.zip") as zf, zf.open("elliptic_txs_edgelist.csv") as f:
        edges = sum(1 for _ in f) - 1
    return {"transactions": n, "columns_per_row": dict(widths), "time_steps": len(steps),
            "rows_per_step_min": min(steps.values()), "rows_per_step_max": max(steps.values()),
            "classes_header": rows[0], "classes": dict(classes), "edges": edges,
            "illicit": classes.get("1", 0), "licit": classes.get("2", 0), "unknown": classes.get("unknown", 0)}


def main() -> int:
    report = {"checked": datetime.now(timezone.utc).isoformat(timespec="seconds"), "datasets": {}}  # noqa: UP017
    hf = {repo: hf_files(repo) for repos in HF_COPIES.values() for repo in repos}
    for key in ("paysim_mirror", "elliptic"):
        d = DATA / key
        archives = sorted(d.glob("*.zip"))
        entry = {"kaggle": kaggle_meta(KAGGLE[key]), "archives": {}, "published": PUBLISHED[key]}
        total = 0
        for a in archives:
            with zipfile.ZipFile(a) as zf:
                members = {n: member_hashes(zf, n) for n in zf.namelist()}
                if key == "paysim_mirror":
                    entry["counts"] = count_paysim(zf)
            for n, m in members.items():
                if n.startswith("__MACOSX/"):
                    m["ignored"] = "macOS resource fork, not read by the loader"
                    continue
                total += m["bytes"]
                m["independent_copies"] = {}
                for repo in HF_COPIES.get(n, []):
                    f = hf[repo].get(n) if isinstance(hf[repo], dict) else None
                    if f:
                        same = (f["lfs_sha256"] == m["sha256"]) if f["lfs_sha256"] else \
                            (f["blob_oid"] == m["blob_sha1"])
                        m["independent_copies"][repo] = {"bytes": f["bytes"], "identical": bool(same)}
            entry["archives"][a.name] = {"bytes": a.stat().st_size, "sha256": sha256_file(a), "members": members}
        entry["member_bytes_total"] = total
        entry["matches_kaggle_byte_count"] = total == entry["kaggle"].get("total_bytes")
        if key == "elliptic":
            entry["counts"] = count_elliptic(d)
        report["datasets"][key] = entry
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: {"kaggle_bytes": v["kaggle"].get("total_bytes"), "member_bytes": v["member_bytes_total"],
                          "match": v["matches_kaggle_byte_count"],
                          "counts": {c: v["counts"].get(c) for c in ("rows", "frauds", "transactions", "edges",
                                                                     "illicit", "licit", "time_steps", "steps")}}
                      for k, v in report["datasets"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
