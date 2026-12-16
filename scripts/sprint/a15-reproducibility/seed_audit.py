"""Static audit of every randomness source in src/fraud_detection: is each one seeded?

    $PY scripts/sprint/a15-reproducibility/seed_audit.py [--out experiments/results/a15-reproducibility/seed_audit.json]

Walks the syntax tree of every module (no imports, nothing is executed) and lists:
- every call to a stochastic constructor or function (numpy generators, scikit-learn estimators and splitters that
  take `random_state`, `DataFrame.sample`, xgboost, imbalanced-learn, shap samplers, the stdlib `random` module) and
  whether it receives a seed (`random_state=`, `seed=`, or a positional argument for `default_rng`/`RandomState`);
- legacy global-state numpy calls (`np.random.rand` and friends), which are seeded only by a global `np.random.seed`;
- places where the iteration order of a `set` can reach an output (`list(set(...))`, `for x in set(...)`,
  `",".join(set(...))`) without `sorted`, because the order of a set of strings depends on PYTHONHASHSEED;
- the builtin `hash()`, which is salted per process for strings.
A static pass cannot prove a seed reaches every draw (a generator may be created seeded and then shared in an
order-dependent way); `ws.py` and `compare_runs.py` check the outputs empirically.
"""

import argparse
import ast
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / "src" / "fraud_detection"

NEEDS_RANDOM_STATE = {
    "RandomForestClassifier", "RandomForestRegressor", "ExtraTreesClassifier", "HistGradientBoostingClassifier",
    "HistGradientBoostingRegressor", "GradientBoostingClassifier", "IsolationForest", "XGBClassifier",
    "train_test_split", "StratifiedShuffleSplit", "ShuffleSplit", "permutation_importance", "resample", "shuffle",
    "KMeans", "MLPClassifier", "SGDClassifier", "SMOTE", "RandomUnderSampler", "RandomOverSampler",
    "DecisionTreeClassifier", "BaggingClassifier", "sample",
}
SHUFFLING_SPLITTERS = {"StratifiedKFold", "KFold"}  # random only with shuffle=True
POSITIONAL_SEED = {"default_rng", "RandomState", "Generator", "SeedSequence"}
LEGACY_GLOBAL = {"rand", "randn", "randint", "choice", "shuffle", "permutation", "normal", "uniform", "random",
                 "random_sample", "seed", "binomial", "poisson", "exponential", "lognormal"}
SEED_KW = {"random_state", "seed", "rng"}


def dotted(node) -> str:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def is_none(node) -> bool:
    return isinstance(node, ast.Constant) and node.value is None


def audit_file(path: Path) -> list[dict]:
    tree = ast.parse(path.read_text())
    rel = str(path.relative_to(REPO))
    rows = []
    stdlib_random = any(isinstance(n, ast.Import) and any(a.name == "random" for a in n.names)
                        for n in ast.walk(tree))
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = dotted(node.func)
        leaf = name.split(".")[-1] if name else ""
        kws = {k.arg: k.value for k in node.keywords if k.arg}
        has_star = any(k.arg is None for k in node.keywords)
        row = None
        if leaf in POSITIONAL_SEED and ("random" in name or name == leaf):
            seeded = bool(node.args) and not is_none(node.args[0]) or any(k in kws for k in SEED_KW)
            row = {"kind": "numpy generator", "call": name, "seeded": seeded}
        elif name.startswith(("np.random.", "numpy.random.")) and leaf in LEGACY_GLOBAL:
            row = {"kind": "numpy global state", "call": name, "seeded": False}
        elif stdlib_random and name.startswith("random."):
            row = {"kind": "stdlib random", "call": name, "seeded": leaf == "Random" and bool(node.args)}
        elif leaf in NEEDS_RANDOM_STATE and (leaf != "sample" or isinstance(node.func, ast.Attribute)):
            if leaf == "sample" and not ({"frac", "n", "random_state"} & set(kws) or node.args):
                continue  # not DataFrame.sample (e.g. tune.sample(space, rng))
            if leaf == "sample" and name.split(".")[0] in {"tune", "self"}:
                continue
            if "rng" in name.split(".")[-2:-1] or name.split(".")[0].endswith("rng"):
                continue  # a method of an already-constructed generator (rng.shuffle, rng.choice)
            seeded = any(k in kws and not is_none(kws[k]) for k in SEED_KW)
            if leaf == "sample" and not seeded and len(node.args) >= 2:
                seeded = True  # helper called as sample(space, rng)
            row = {"kind": "random_state argument", "call": name, "seeded": seeded or has_star,
                   "note": "seed may arrive through **kwargs" if has_star and not seeded else None}
        elif leaf in SHUFFLING_SPLITTERS:
            shuffles = "shuffle" in kws and not (isinstance(kws["shuffle"], ast.Constant) and not kws["shuffle"].value)
            row = {"kind": "cv splitter", "call": name, "seeded": (not shuffles) or "random_state" in kws,
                   "note": "shuffle=True" if shuffles else "no shuffle: deterministic"}
        elif name == "hash":
            row = {"kind": "builtin hash()", "call": name, "seeded": False,
                   "note": "salted per process for str/bytes unless PYTHONHASHSEED is fixed"}
        elif name == "set" or isinstance(node.func, ast.Name) and node.func.id == "frozenset":
            parent = parents.get(node)
            ordered_use = None
            if isinstance(parent, ast.Call) and dotted(parent.func) in {"list", "tuple", "enumerate"}:
                ordered_use = f"{dotted(parent.func)}(set(...))"
            elif isinstance(parent, ast.Call) and dotted(parent.func).endswith(".join"):
                ordered_use = "join(set(...))"
            elif isinstance(parent, ast.For | ast.comprehension) and parent.iter is node:
                ordered_use = "iteration over set(...)"
            if ordered_use:
                row = {"kind": "set iteration order", "call": ordered_use, "seeded": False,
                       "note": "order of a set of strings depends on PYTHONHASHSEED"}
        if row:
            rows.append({"file": rel, "line": node.lineno, **{k: v for k, v in row.items() if v is not None}})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="experiments/results/a15-reproducibility/seed_audit.json")
    a = p.parse_args()
    rows = []
    for path in sorted(SRC.rglob("*.py")):
        rows += audit_file(path)
    by_kind = {}
    for r in rows:
        k = by_kind.setdefault(r["kind"], {"sites": 0, "seeded": 0})
        k["sites"] += 1
        k["seeded"] += bool(r["seeded"])
    unseeded = [r for r in rows if not r["seeded"]]
    res = {"modules": len(list(SRC.rglob("*.py"))), "sites": len(rows), "by_kind": by_kind, "unseeded": unseeded,
           "all": rows}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({"modules": res["modules"], "sites": res["sites"], "by_kind": by_kind}, indent=1))
    for r in unseeded:
        print(f"  NOT SEEDED {r['file']}:{r['line']} {r['kind']}: {r['call']} {r.get('note', '')}")


if __name__ == "__main__":
    main()
