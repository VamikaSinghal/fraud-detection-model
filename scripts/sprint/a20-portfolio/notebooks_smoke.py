"""Do the five notebooks run, and what do they change? Executes notebooks/01..05 in order with nbclient (headless,
the venv's Python kernel, working directory notebooks/ as Jupyter would use), in a workspace that already holds the
pipeline's data and artifacts. For each notebook: success, seconds, the first error, and the SHA-256 of
data/processed/{train,val,test}.parquet before and after, so a notebook that rewrites the pipeline's inputs shows up.
Executed copies go to a temporary folder; the workspace's .ipynb files are not modified.

Run it only in a throwaway workspace (a clean copy after the pipeline): notebook 02 rewrites data/processed/.

Usage (from the workspace root): $PY scripts/sprint/a20-portfolio/notebooks_smoke.py [--out notebooks_smoke.json]
"""

import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

NOTEBOOKS = ["01_eda", "02_features", "03_modeling", "04_trust", "05_trust_layer"]


def digest(paths) -> dict:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] if p.exists() else None for p in paths}


def main():
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=None)
    p.add_argument("--timeout", type=int, default=600, help="seconds per cell")
    a = p.parse_args()
    root = Path.cwd()
    splits = [root / "data" / "processed" / f"{s}.parquet" for s in ("train", "val", "test")]
    res = {"workspace": root.name, "notebooks": []}
    with tempfile.TemporaryDirectory() as tmp:
        for name in NOTEBOOKS:
            nb = nbformat.read(root / "notebooks" / f"{name}.ipynb", as_version=4)
            before = digest(splits)
            client = NotebookClient(nb, timeout=a.timeout, kernel_name="python3",
                                    resources={"metadata": {"path": str(root / "notebooks")}})
            t0 = time.time()
            entry = {"notebook": name, "code_cells": sum(c.cell_type == "code" for c in nb.cells)}
            try:
                client.execute()
                entry["ok"] = True
            except CellExecutionError as e:
                entry["ok"] = False
                entry["error"] = str(e).strip().splitlines()[-1][:300]
            except Exception as e:  # noqa: BLE001 - kernel start-up and timeouts
                entry["ok"] = False
                entry["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            entry["seconds"] = round(time.time() - t0, 1)
            after = digest(splits)
            entry["rewrote_processed_splits"] = sorted(k for k in after if after[k] != before[k])
            nbformat.write(nb, Path(tmp) / f"{name}.executed.ipynb")
            res["notebooks"].append(entry)
            print(f"{name}: ok={entry['ok']} {entry['seconds']}s rewrote={entry['rewrote_processed_splits']}"
                  + (f" error={entry.get('error')}" if not entry["ok"] else ""), flush=True)
    text = json.dumps(res, indent=2)
    if a.out:
        Path(a.out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
