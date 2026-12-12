"""Static audit of the environment definition: what does the repository pin, and does anything use the pins?

    $PY scripts/sprint/a15-reproducibility/env_audit.py [--out experiments/results/a15-reproducibility/env_audit.json]

Reads uv.lock, pyproject.toml, Makefile, Dockerfile, .python-version and the CI workflow (nothing is installed, no
network). Reports:
- packages the lock resolves to more than one version, and the marker that picks each (a lock that forks on the
  Python version gives a Python 3.12 user different numerical libraries from a Python 3.11 user);
- for the numerical packages, the installed version against the locked version for this interpreter;
- for packages with native code (xgboost, scikit-learn, numpy, scipy, pyarrow, shap), which platforms the lock has
  wheels for, and whether every artifact carries a hash;
- whether each install path (make setup, CI, Dockerfile) uses the lock (`uv sync`, `--locked`, `--frozen`) or
  resolves afresh from the `>=` ranges in pyproject.toml;
- floating references: base images and tool versions without a digest or pin.
"""

import argparse
import json
import re
import sys
import tomllib
from importlib import metadata
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
NUMERIC = ["numpy", "pandas", "scikit-learn", "scipy", "xgboost", "shap", "pyarrow", "joblib", "imbalanced-learn",
           "matplotlib", "seaborn", "numba", "llvmlite"]
NATIVE = ["xgboost", "scikit-learn", "numpy", "scipy", "pyarrow", "shap", "pandas"]


def platform_of(wheel_url: str) -> str:
    name = wheel_url.rsplit("/", 1)[-1]
    tag = name[:-4].split("-")[-1]
    py = name[:-4].split("-")[-3]
    if "macosx" in tag:
        os_ = "macos-" + ("arm64" if "arm64" in tag else "x86_64" if "x86_64" in tag else "universal2")
    elif "linux" in tag:
        os_ = ("musllinux-" if "musl" in tag else "linux-") + ("aarch64" if "aarch64" in tag else "x86_64"
                                                                 if "x86_64" in tag else tag.split("_")[-1])
    elif "win" in tag:
        os_ = "windows-" + ("arm64" if "arm64" in tag else "amd64" if "amd64" in tag else "x86")
    else:
        os_ = tag
    return f"{os_}:{py}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="experiments/results/a15-reproducibility/env_audit.json")
    a = p.parse_args()
    lock = tomllib.loads((REPO / "uv.lock").read_text())
    proj = tomllib.loads((REPO / "pyproject.toml").read_text())
    pkgs = lock["package"]
    by_name = {}
    for pk in pkgs:
        by_name.setdefault(pk["name"], []).append(pk)
    forks = {n: [{"version": v["version"], "markers": v.get("resolution-markers", []),
                  "wheels": len(v.get("wheels", [])), "sdist_only": "sdist" in v and not v.get("wheels")}
                 for v in vs] for n, vs in by_name.items() if len(vs) > 1}
    # a version the lock selects for some platform although it ships no wheel at all: it must build from source
    sdist_only = [{"package": f"{pk['name']}=={pk['version']}", "markers": pk.get("resolution-markers", []),
                   "uploaded": pk.get("sdist", {}).get("upload-time")}
                  for pk in pkgs if pk.get("source", {}).get("registry") and "sdist" in pk and not pk.get("wheels")]
    py311 = {}
    for n, vs in by_name.items():
        pick = vs[0]
        if len(vs) > 1:
            cands = [v for v in vs if any("< '3.12'" in m for m in v.get("resolution-markers", []))]
            pick = cands[0] if cands else vs[0]
        py311[n] = pick
    installed = {}
    for n in NUMERIC:
        try:
            inst = metadata.version(n)
        except metadata.PackageNotFoundError:
            inst = None
        installed[n] = {"installed": inst, "locked_py311": py311[n]["version"] if n in py311 else None,
                        "locked_all": sorted({v["version"] for v in by_name.get(n, [])}),
                        "match": inst is not None and n in py311 and inst == py311[n]["version"]}
    native = {}
    for n in NATIVE:
        v = py311.get(n)
        if not v:
            continue
        wheels = v.get("wheels", [])
        plats = sorted({platform_of(w["url"]).split(":")[0] for w in wheels
                        if "cp311" in w["url"] or "py3-none" in w["url"] or "abi3" in w["url"]})
        native[n] = {"version": v["version"], "cp311_platforms": plats, "wheels": len(wheels),
                     "all_wheels_hashed": all("hash" in w for w in wheels), "has_sdist": "sdist" in v,
                     "macos_arm64_wheel": [w["url"].rsplit("/", 1)[-1] for w in wheels
                                           if "macosx" in w["url"] and "arm64" in w["url"]
                                           and ("cp311" in w["url"] or "py3-none" in w["url"])][:2]}
    unhashed = [f"{pk['name']}=={pk['version']}" for pk in pkgs
                if pk.get("source", {}).get("registry") and not all("hash" in w for w in pk.get("wheels", []))]
    declared = proj["project"]["dependencies"]
    lock_requires = [r for r in next(pk for pk in pkgs if pk["name"] == proj["project"]["name"])
                     ["metadata"]["requires-dist"] if "marker" not in r]
    lock_specs = sorted(f"{r['name']}{r.get('specifier', '')}" for r in lock_requires)
    makefile = (REPO / "Makefile").read_text()
    docker = (REPO / "Dockerfile").read_text()
    ci = (REPO / ".github" / "workflows" / "ci.yml").read_text()

    def uses_lock(text: str) -> bool:
        return bool(re.search(r"uv sync|--locked|--frozen|uv\.lock|uv export|requirements.*\.txt", text))

    setup = re.search(r"^setup:\n((?:\t.*\n)+)", makefile, re.M).group(1)
    res = {
        "python_running": sys.version.split()[0],
        "requires_python": proj["project"]["requires-python"], "lock_requires_python": lock["requires-python"],
        "python_version_file": (REPO / ".python-version").read_text().strip(),
        "lock_packages": len(pkgs), "lock_distinct_names": len(by_name),
        "version_forks": forks,
        "locked_versions_without_any_wheel": sdist_only,
        "numeric_packages": installed,
        "native_packages": native,
        "packages_with_unhashed_wheels": unhashed,
        "pyproject_ranges": declared,
        "lock_matches_pyproject_dependencies": sorted(d.replace(" ", "") for d in declared) == lock_specs,
        "install_paths": {
            "make setup": {"commands": [ln.strip() for ln in setup.splitlines()], "uses_lock": uses_lock(setup)},
            "Makefile recipes": {"uv_run_calls": len(re.findall(r"uv run", makefile)),
                                 "note": "`uv run` syncs the project environment to uv.lock before running unless "
                                         "--no-sync is given, so recipes after `make setup` use the locked versions "
                                         "of locked packages; extras installed by `make setup` are left in place"},
            "ci": {"install": re.findall(r"uv (?:venv|pip|sync)[^\n]*", ci), "uses_lock": uses_lock(ci),
                   "runner": re.findall(r"runs-on: (\S+)", ci), "actions": re.findall(r"uses: (\S+)", ci)},
            "Dockerfile": {"from": re.findall(r"^FROM (\S+)", docker, re.M),
                           "install": re.findall(r"^RUN (.*(?:pip|uv).*)$", docker, re.M),
                           "uses_lock": uses_lock(docker), "copies_lock": "uv.lock" in docker,
                           "base_image_pinned_by_digest": "@sha256:" in docker},
        },
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    brief = {k: res[k] for k in ("python_running", "requires_python", "python_version_file", "lock_packages",
                                 "lock_distinct_names", "lock_matches_pyproject_dependencies")}
    print(json.dumps(brief, indent=1))
    print("forks:", {n: [v["version"] for v in vs] for n, vs in forks.items()})
    print("no wheel:", json.dumps(sdist_only, indent=1))
    print("numeric:", {n: (v["installed"], v["locked_py311"]) for n, v in installed.items()})
    print("native:", json.dumps({n: (v["version"], v["cp311_platforms"]) for n, v in native.items()}, indent=1))
    print("unhashed:", unhashed[:5], len(unhashed))
    print(json.dumps(res["install_paths"], indent=1))


if __name__ == "__main__":
    main()
