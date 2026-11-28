"""Which locked packages end up in the serving image, and at which versions?

Run from the worktree root:
    $PY scripts/sprint/a13-security/lock_closure.py [--out experiments/results/a13-security/lock_closure.json]

Walks uv.lock from the project's base dependencies plus the `serve` extra (what the Dockerfile installs), following
each package's dependencies (markers are ignored, so the closure is a superset for any one platform). Prints the
security-relevant packages with their locked versions, and which of them are only in the dev/demo/llm extras.
The Dockerfile and CI install with `uv pip install`, which does not read uv.lock, so these are the versions a
`uv sync --frozen` would give, not necessarily the versions in an image built today.
"""

import argparse
import json
import tomllib
from pathlib import Path

WATCH = ["fastapi", "starlette", "uvicorn", "pydantic", "pydantic-core", "h11", "anyio", "httpx", "httpcore", "jinja2",
         "requests", "urllib3", "streamlit", "tornado", "joblib", "pillow", "pyarrow", "protobuf", "python-multipart",
         "certifi", "idna", "setuptools", "numpy", "scikit-learn", "anthropic", "jupyter-server", "notebook",
         "nbconvert", "pygments", "fonttools", "matplotlib", "shap", "xgboost", "numba", "cloudpickle", "kaggle",
         "tqdm", "pyyaml", "markupsafe", "websockets", "watchdog", "gitpython", "bleach", "mistune", "jupyterlab"]


def closure(pkgs: dict, roots: list[str]) -> set[str]:
    seen, stack = set(), list(roots)
    while stack:
        name = stack.pop()
        if name in seen or name not in pkgs:
            continue
        seen.add(name)
        for dep in pkgs[name].get("dependencies", []):
            stack.append(dep["name"])
    return seen


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="experiments/results/a13-security/lock_closure.json")
    a = p.parse_args()
    lock = tomllib.loads(Path("uv.lock").read_text())
    pkgs = {pk["name"]: pk for pk in lock["package"]}
    project = next(pk for pk in lock["package"] if pk.get("source", {}).get("editable") == "." or
                   pk.get("source", {}).get("virtual") == ".")
    base = [d["name"] for d in project.get("dependencies", [])]
    extras = {k: [d["name"] for d in v] for k, v in project.get("optional-dependencies", {}).items()}
    serve = closure(pkgs, base + extras.get("serve", []))
    everything = closure(pkgs, base + [n for v in extras.values() for n in v])
    rows = [{"package": n, "version": pkgs[n]["version"], "in_serving_image": n in serve}
            for n in WATCH if n in pkgs]
    out = {"project": project["name"], "packages_locked": len(pkgs), "serving_closure": len(serve),
           "all_extras_closure": len(everything), "extras": sorted(extras), "watch": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))
    print(f"{out['packages_locked']} locked, {out['serving_closure']} in base+serve, "
          f"{out['all_extras_closure']} with every extra")
    for r in rows:
        print(f"  {r['package']:18s} {r['version']:12s} {'image' if r['in_serving_image'] else 'dev/demo/llm only'}")


if __name__ == "__main__":
    main()
