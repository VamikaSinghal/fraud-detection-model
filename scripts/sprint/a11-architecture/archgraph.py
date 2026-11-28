"""Static architecture measurements of src/fraud_detection (stdlib `ast` only, nothing is imported or executed).

What it measures, each written to experiments/results/a11-architecture/<name>.json:

- import_graph: internal import edges (module-level vs lazy, i.e. inside a function), strongly connected components
  (cycles) for both, fan-in / fan-out, Martin instability, and edges that point "up" the documented layering.
- modules: lines, statements, functions, classes per module.
- functions: length and McCabe complexity for every function and method. Complexity = 1 + one per if / elif /
  for / while / except / assert / conditional expression / match case / comprehension clause, plus (operands - 1) per
  boolean operator; nested functions are scored separately.
- dead_code: module-level functions, classes and UPPERCASE constants with no reference anywhere in src/, tests/ or
  scripts/ (resolved through imports, attribute access on imported modules, string constants such as
  monkeypatch targets, and pyproject/Makefile entry points), and those referenced only by tests.
- import_time: module-level path bindings derived from `config` (frozen at import, so monkeypatching config later
  does not move them), function defaults that capture config values at definition time, and module-level calls.
- magic_numbers: numeric literals outside plotting calls that occur in two or more modules, plus literals equal to a
  config constant.
- error_handling: bare / broad except clauses and what their handler does.
- clones: identical statement windows (identifiers and literals normalised) shared by different functions.
- scoring_paths: every predict_proba call and every engineer()/to_matrix() call outside features.py.
- artifact_flow: which module reads and which writes each models/*.json|joblib and reports/*.md artifact, and every
  artifact a step in `make trust` / `make real` / `make all` reads before the step that writes it has run.

Usage (from the repository root): $PY scripts/sprint/a11-architecture/archgraph.py [--out DIR]
"""

import argparse
import ast
import copy
import functools
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
PKG = "fraud_detection"
OUT = ROOT / "experiments" / "results" / "a11-architecture"

# Documented layering (ARCHITECTURE.md "Layers"), lowest first. An import from a lower rank to a higher rank is an
# upward dependency. Serving sits beside the trust layer: predict.score() applies the attachments.
LAYERS = {
    "foundation": ["config", "schema", "tracking", "runlog"],
    "data": ["synth", "data", "sequence"],
    "features": ["features"],
    "model": ["train", "tune", "evaluate"],
    "attach": ["calibration", "conformal", "ood"],
    "decision": ["predict"],
    "measure": ["adversarial", "counterfactual", "poison", "drift", "replay", "uncertainty", "fairness", "thresholds",
                "privacy", "stability", "ablation", "experiments", "policy", "feedback", "safety_evals", "scorecard",
                "confidence", "explain", "monitor", "narrate", "bench"],
    "gate": ["release", "lineage"],
    "document": ["model_card", "report", "site", "threat_model", "datasheet", "research_dashboard"],
    "serving": ["api", "dashboard"],
}
RANK = {layer: i for i, layer in enumerate(LAYERS)}
PLOT_FUNCS = {"subplots", "figure", "savefig", "plot", "bar", "barh", "scatter", "hist", "text", "set", "legend",
              "axhline", "axvline", "imshow", "colorbar", "fill_between", "errorbar", "annotate", "set_xlim",
              "set_ylim", "tight_layout", "step", "set_xticks", "set_yticks", "set_xticklabels", "set_yticklabels",
              "grid", "boxplot", "violinplot", "pie", "stackplot", "semilogy", "semilogx", "loglog", "twinx",
              "suptitle", "subplots_adjust", "add_subplot", "axis", "margins", "ticklabel_format", "hlines", "vlines"}
PLOT_KW = {"figsize", "dpi", "fontsize", "alpha", "lw", "linewidth", "s", "rotation", "ms", "markersize", "zorder",
           "pad", "width", "height", "bbox_to_anchor", "loc", "ncol", "fontweight", "capsize", "elinewidth"}
PATH_ATTRS = {"ROOT", "RAW_DIR", "PROCESSED_DIR", "MODELS_DIR", "FIGURES_DIR", "RESULTS_PATH", "RAW_CSV"}


def layer_of(mod: str) -> str:
    short = mod.removeprefix(PKG + ".")
    if short.startswith("benchmark"):
        return "benchmark"
    for layer, names in LAYERS.items():
        if short in names:
            return layer
    return "other"


# ---------------------------------------------------------------- parsing helpers

def modules(src: Path = SRC) -> dict[str, Path]:
    out = {}
    for p in sorted((src / PKG).rglob("*.py")):
        parts = list(p.relative_to(src).with_suffix("").parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        out[".".join(parts)] = p
    return out


@functools.cache
def _parse_cached(path: str) -> ast.Module:
    return ast.parse(Path(path).read_text(), filename=path)


def parse(path: Path) -> ast.Module:
    """Parsed tree, cached per file. Callers must not mutate it (clones() works on a deep copy)."""
    return _parse_cached(str(path))


def _parents(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    par = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            par[child] = node
    return par


def _in_function(node, par) -> bool:
    while node in par:
        node = par[node]
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            return True
    return False


def _resolve_from(mod: str, is_pkg: bool, node: ast.ImportFrom) -> str | None:
    if node.level == 0:
        return node.module
    base = mod.split(".") if is_pkg else mod.split(".")[:-1]
    base = base[: len(base) - (node.level - 1)]
    return ".".join(base + ([node.module] if node.module else []))


def import_edges(mods: dict[str, Path]) -> list[dict]:
    edges = []
    for mod, path in mods.items():
        tree = parse(path)
        par = _parents(tree)
        is_pkg = path.name == "__init__.py"
        for node in ast.walk(tree):
            targets = []
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.startswith(PKG):
                        parts = a.name.split(".")
                        while parts and ".".join(parts) not in mods:
                            parts.pop()
                        if parts:
                            targets.append((".".join(parts), [a.name]))
            elif isinstance(node, ast.ImportFrom):
                base = _resolve_from(mod, is_pkg, node)
                if not base or not base.startswith(PKG):
                    continue
                for a in node.names:
                    sub = f"{base}.{a.name}"
                    if sub in mods:
                        targets.append((sub, [a.name]))
                    elif base in mods:
                        targets.append((base, [a.name]))
            for dst, names in targets:
                if dst == mod or dst == PKG:
                    continue
                edges.append({"src": mod, "dst": dst, "kind": "lazy" if _in_function(node, par) else "top",
                              "line": node.lineno, "names": names})
    return edges


def tarjan(nodes, adj) -> list[list[str]]:
    index, low, on, stack, out, counter = {}, {}, set(), [], [], [0]

    def strong(v):
        index[v] = low[v] = counter[0]; counter[0] += 1
        stack.append(v); on.add(v)
        for w in adj.get(v, ()):
            if w not in index:
                strong(w); low[v] = min(low[v], low[w])
            elif w in on:
                low[v] = min(low[v], index[w])
        if low[v] == index[v]:
            comp = []
            while True:
                w = stack.pop(); on.discard(w); comp.append(w)
                if w == v:
                    break
            out.append(sorted(comp))

    for v in sorted(nodes):
        if v not in index:
            strong(v)
    return [c for c in out if len(c) > 1]


def graph_facts(mods, edges) -> dict:
    nodes = sorted(mods)
    res = {}
    for scope in ("top", "all"):
        es = [e for e in edges if scope == "all" or e["kind"] == "top"]
        adj = defaultdict(set)
        for e in es:
            adj[e["src"]].add(e["dst"])
        fan_out = {n: len(adj.get(n, ())) for n in nodes}
        fan_in = Counter()
        for ds in adj.values():
            for d in ds:
                fan_in[d] += 1
        res[scope] = {
            "edges": sum(len(v) for v in adj.values()),
            "cycles": tarjan(nodes, adj),
            "fan_in": dict(sorted(((n, fan_in.get(n, 0)) for n in nodes), key=lambda kv: -kv[1])),
            "fan_out": dict(sorted(fan_out.items(), key=lambda kv: -kv[1])),
            "instability": {n: round(fan_out[n] / (fan_out[n] + fan_in.get(n, 0)), 2)
                            for n in nodes if fan_out[n] + fan_in.get(n, 0)},
        }
    upward = []
    for e in edges:
        ls, ld = layer_of(e["src"]), layer_of(e["dst"])
        if ls in RANK and ld in RANK and RANK[ld] > RANK[ls]:
            upward.append({**e, "src_layer": ls, "dst_layer": ld})
    layer_edges = Counter((layer_of(e["src"]), layer_of(e["dst"])) for e in {(e["src"], e["dst"]): e
                                                                              for e in edges}.values())
    measure = set(LAYERS["measure"])
    peer = sorted({(e["src"], e["dst"]) for e in edges
                   if e["src"].removeprefix(PKG + ".") in measure and e["dst"].removeprefix(PKG + ".") in measure})
    res["upward_edges"] = upward
    res["layer_edges"] = {f"{a} -> {b}": n for (a, b), n in sorted(layer_edges.items())}
    res["measure_to_measure_edges"] = [list(x) for x in peer]
    res["isolated_from_package"] = [n for n in nodes if res["all"]["fan_in"].get(n, 0) == 0
                                    and res["all"]["fan_out"].get(n, 0) == 0]
    return res


# ---------------------------------------------------------------- sizes and complexity

def _complexity(fn) -> int:
    score = 1
    stack = list(ast.iter_child_nodes(fn))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            continue
        if isinstance(node, (ast.If, ast.IfExp, ast.For, ast.AsyncFor, ast.While, ast.ExceptHandler, ast.Assert)):
            score += 1
        elif isinstance(node, ast.comprehension):
            score += 1 + len(node.ifs)
        elif isinstance(node, ast.BoolOp):
            score += len(node.values) - 1
        elif isinstance(node, ast.match_case):
            score += 1
        stack.extend(ast.iter_child_nodes(node))
    return score


def _functions(tree, mod: str) -> list[dict]:
    fns = []
    stack = [(tree, "")]
    while stack:
        node, prefix = stack.pop()
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                q = f"{prefix}{child.name}"
                fns.append({"module": mod, "function": q, "line": child.lineno,
                            "length": child.end_lineno - child.lineno + 1, "complexity": _complexity(child),
                            "args": len(child.args.args) + len(child.args.kwonlyargs)})
                stack.append((child, q + "."))
            elif isinstance(child, ast.ClassDef):
                stack.append((child, f"{prefix}{child.name}."))
            else:
                stack.append((child, prefix))
    return sorted(fns, key=lambda f: f["line"])


def module_sizes(mods) -> tuple[list[dict], list[dict]]:
    mrows, frows = [], []
    for mod, path in mods.items():
        text = path.read_text()
        tree = parse(path)
        lines = text.splitlines()
        code_lines = {n.lineno for n in ast.walk(tree) if isinstance(n, ast.stmt)}
        code = len(code_lines)
        fns = _functions(tree, mod)
        frows += fns
        mrows.append({"module": mod, "lines": len(lines), "statement_lines": code, "functions": len(fns),
                      "classes": sum(isinstance(n, ast.ClassDef) for n in ast.walk(tree)),
                      "max_complexity": max((f["complexity"] for f in fns), default=0)})
    return mrows, frows


# ---------------------------------------------------------------- references and dead code

def _file_imports(tree, mods, mod_of_file=None, is_pkg=False):
    """local name -> ('module', target) or ('symbol', (module, name))."""
    table = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.startswith(PKG):
                    if a.asname:
                        table[a.asname] = ("module", a.name)
                    else:
                        table[a.name.split(".")[0]] = ("pkg", PKG)
        elif isinstance(node, ast.ImportFrom):
            base = _resolve_from(mod_of_file or "", is_pkg, node) if node.level else node.module
            if not base or not base.startswith(PKG):
                continue
            for a in node.names:
                local = a.asname or a.name
                if f"{base}.{a.name}" in mods:
                    table[local] = ("module", f"{base}.{a.name}")
                else:
                    table[local] = ("symbol", (base, a.name))
    return table


def definitions(mods) -> dict[tuple[str, str], dict]:
    defs = {}
    for mod, path in mods.items():
        tree = parse(path)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                defs[(mod, node.name)] = {"kind": "class" if isinstance(node, ast.ClassDef) else "function",
                                          "line": node.lineno, "decorated": bool(node.decorator_list)}
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for t in targets:
                    for n in ast.walk(t):
                        if isinstance(n, ast.Name) and n.id.isupper():
                            defs[(mod, n.id)] = {"kind": "constant", "line": node.lineno}
    return defs


def references(mods, files: dict[str, list[Path]], defs) -> dict[tuple[str, str], Counter]:
    """For every definition, count references by area (src, tests, scripts, config)."""
    refs = defaultdict(Counter)
    names_by_mod = defaultdict(set)
    for (m, n) in defs:
        names_by_mod[m].add(n)
    by_name = defaultdict(list)
    for (m, n) in defs:
        by_name[n].append((m, n))
    file_mod = {str(p): m for m, p in mods.items()}
    for area, paths in files.items():
        for path in paths:
            try:
                tree = parse(path)
            except SyntaxError:
                continue
            own = file_mod.get(str(path))
            table = _file_imports(tree, mods, own, path.name == "__init__.py")
            for node in ast.walk(tree):
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                    if own and node.id in names_by_mod[own]:
                        refs[(own, node.id)][area + ("_self" if area == "src" else "")] += 1
                    kind = table.get(node.id)
                    if kind and kind[0] == "symbol" and (kind[1][0], kind[1][1]) in defs:
                        refs[kind[1]][area] += 1
                elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                    kind = table.get(node.value.id)
                    if kind and kind[0] == "module" and (kind[1], node.attr) in defs:
                        refs[(kind[1], node.attr)][area] += 1
                elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Attribute):
                    dotted = ast.unparse(node.value)
                    if dotted in mods and (dotted, node.attr) in defs:
                        refs[(dotted, node.attr)][area] += 1
                elif isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in by_name:
                    for key in by_name[node.value]:
                        refs[key][area + "_string"] += 1
    for extra in ("pyproject.toml", "Makefile", "Dockerfile"):
        p = ROOT / extra
        if p.exists():
            for m_, fn in re.findall(r"(fraud_detection[\w.]*):(\w+)", p.read_text()):
                if (m_, fn) in defs:
                    refs[(m_, fn)]["entry_point"] += 1
    return refs


def dead_code(mods, defs, refs) -> dict:
    dead, test_only, script_only = [], [], []
    for (m, n), info in sorted(defs.items()):
        if n.startswith("__") or n in {"main"} and refs[(m, n)]:
            continue
        r = refs[(m, n)]
        if info.get("decorated"):
            r["decorator_registration"] += 1  # e.g. @app.get routes: used by the framework, not by name
        prod = r["src"] + r["src_self"] + r["src_string"] + r["entry_point"] + r["decorator_registration"]
        row = {"module": m, "name": n, "kind": info["kind"], "line": info["line"], "refs": dict(r)}
        if not sum(r.values()):
            dead.append(row)
        elif not prod and (r["tests"] or r["tests_string"]) and not (r["scripts"] or r["scripts_string"]):
            test_only.append(row)
        elif not prod and not (r["tests"] or r["tests_string"]):
            script_only.append(row)
    return {"unreferenced": dead, "referenced_only_by_tests": test_only, "referenced_only_by_scripts": script_only}


# ---------------------------------------------------------------- import-time behaviour

def _config_attrs(expr, config_names) -> set[str]:
    found = set()
    for n in ast.walk(expr):
        if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id in config_names:
            found.add(n.attr)
    return found


def import_time(mods) -> dict:
    bindings, defaults, calls = [], [], []
    for mod, path in mods.items():
        tree = parse(path)
        cfg = {k for k, v in _file_imports(tree, mods, mod, path.name == "__init__.py").items()
               if v == ("module", f"{PKG}.config")}
        if mod == f"{PKG}.config":
            continue
        for node in tree.body:
            if isinstance(node, (ast.Assign, ast.AnnAssign)) and node.value is not None:
                attrs = _config_attrs(node.value, cfg)
                if attrs:
                    t = node.targets[0] if isinstance(node, ast.Assign) else node.target
                    bindings.append({"module": mod, "line": node.lineno, "name": ast.unparse(t),
                                     "config": sorted(attrs), "path": bool(attrs & PATH_ATTRS),
                                     "expr": ast.unparse(node.value)[:120]})
                if isinstance(node.value, ast.Call):
                    calls.append({"module": mod, "line": node.lineno, "call": ast.unparse(node.value.func)[:60],
                                  "assigned": True})
            elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                calls.append({"module": mod, "line": node.lineno, "call": ast.unparse(node.value.func)[:60],
                              "assigned": False})
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                args = node.args.args[-len(node.args.defaults):] if node.args.defaults else []
                pairs = list(zip(args, node.args.defaults, strict=False))
                pairs += [(a, d) for a, d in zip(node.args.kwonlyargs, node.args.kw_defaults, strict=False) if d]
                for a, d in pairs:
                    attrs = _config_attrs(d, cfg)
                    if attrs:
                        defaults.append({"module": mod, "function": node.name, "line": node.lineno, "arg": a.arg,
                                         "config": sorted(attrs), "path": bool(attrs & PATH_ATTRS)})
    return {"module_level_config_bindings": bindings, "definition_time_defaults": defaults,
            "module_level_calls": calls}


# ---------------------------------------------------------------- magic numbers

def magic_numbers(mods) -> dict:
    occurrences = defaultdict(list)
    for mod, path in mods.items():
        tree = parse(path)
        par = _parents(tree)
        for node in ast.walk(tree):
            if not (isinstance(node, ast.Constant) and isinstance(node.value, (int, float))
                    and not isinstance(node.value, bool)):
                continue
            # skip plotting arguments
            p, ctx, skip = par.get(node), None, False
            while p is not None and not isinstance(p, ast.stmt):
                if isinstance(p, ast.keyword):
                    ctx = ctx or f"kw:{p.arg}"
                    if p.arg in PLOT_KW:
                        skip = True
                if isinstance(p, ast.Call):
                    fname = p.func.attr if isinstance(p.func, ast.Attribute) else getattr(p.func, "id", "")
                    ctx = ctx or f"call:{fname}"
                    if fname in PLOT_FUNCS:
                        skip = True
                p = par.get(p)
            if skip:
                continue
            v = node.value
            if isinstance(node, ast.Constant) and par.get(node) and isinstance(par[node], ast.UnaryOp) \
                    and isinstance(par[node].op, ast.USub):
                v = -v
            occurrences[v].append({"module": mod.removeprefix(PKG + "."), "line": node.lineno, "context": ctx})
    trivial = {0, 1, 2, -1, 3, 4, 100}
    shared = {}
    for v, occ in occurrences.items():
        ms = sorted({o["module"] for o in occ})
        if len(ms) >= 2 and v not in trivial:
            shared[repr(v)] = {"modules": ms, "n": len(occ), "where": occ}
    cfg_vals = {}
    cfg_tree = parse(mods[f"{PKG}.config"])
    for node in cfg_tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) \
                and isinstance(node.value.value, (int, float)):
            cfg_vals[node.targets[0].id] = node.value.value
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Tuple):
            for t, v in zip(node.targets[0].elts, node.value.elts, strict=False):
                if isinstance(v, ast.Constant):
                    cfg_vals[t.id] = v.value
    typed = defaultdict(list)
    for mod, path in mods.items():
        for node in ast.walk(parse(path)):
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                typed[(type(node.value), node.value)].append({"module": mod.removeprefix(PKG + "."),
                                                              "line": node.lineno})
    equal_to_config = {k: [o for o in typed.get((type(v), v), []) if o["module"] != "config"]
                       for k, v in cfg_vals.items() if isinstance(v, (int, float)) and v not in trivial}
    return {"shared_literals": dict(sorted(shared.items(), key=lambda kv: -len(kv[1]["modules"]))),
            "literals_equal_to_config_constants": {k: v for k, v in equal_to_config.items() if v}}


# ---------------------------------------------------------------- error handling

def error_handling(mods) -> list[dict]:
    rows = []
    for mod, path in mods.items():
        tree = parse(path)
        src_lines = path.read_text().splitlines()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Try):
                continue
            for h in node.handlers:
                t = ast.unparse(h.type) if h.type else None
                names = {ast.unparse(e) for e in (h.type.elts if isinstance(h.type, ast.Tuple) else [h.type])} \
                    if h.type else set()
                broad = t is None or bool(names & {"Exception", "BaseException"})
                body = h.body
                if any(isinstance(b, ast.Raise) for b in ast.walk(ast.Module(body=body, type_ignores=[]))):
                    action = "re-raises"
                elif all(isinstance(b, ast.Pass) for b in body):
                    action = "pass"
                elif all(isinstance(b, ast.Continue) for b in body):
                    action = "continue"
                elif any(isinstance(b, ast.Return) for b in body):
                    action = "return " + (ast.unparse(next(b for b in body if isinstance(b, ast.Return)).value)
                                          if next(b for b in body if isinstance(b, ast.Return)).value else "None")
                else:
                    action = "fallback: " + "; ".join(ast.unparse(b) for b in body)[:80]
                guarded = [ast.unparse(n.func)[:40] for b in node.body for n in ast.walk(b) if isinstance(n, ast.Call)]
                rows.append({"module": mod.removeprefix(PKG + "."), "line": h.lineno, "type": t, "broad": broad,
                             "action": action, "noqa": "noqa" in src_lines[h.lineno - 1],
                             "guards": guarded[:4]})
    return rows


# ---------------------------------------------------------------- clones

class _Norm(ast.NodeTransformer):
    def visit_Name(self, node):
        return ast.copy_location(ast.Name(id="_", ctx=node.ctx), node)

    def visit_arg(self, node):
        return ast.copy_location(ast.arg(arg="_"), node)

    def visit_Constant(self, node):
        return ast.copy_location(ast.Constant(value=type(node.value).__name__), node)


class _StatementNormaliser:
    """Normalised dump of a statement (identifiers and literals replaced), cached per statement object."""

    def __init__(self):
        self.cache = {}

    def __call__(self, stmt) -> str:
        if id(stmt) not in self.cache:
            self.cache[id(stmt)] = ast.dump(_Norm().visit(copy.deepcopy(stmt)))
        return self.cache[id(stmt)]


def _stmt_lists(fn):
    for node in ast.walk(fn):
        for field in ("body", "orelse", "finalbody"):
            seq = getattr(node, field, None)
            if isinstance(seq, list) and seq and isinstance(seq[0], ast.stmt):
                yield seq


def clones(mods, window: int = 4, min_lines: int = 6) -> list[dict]:
    seen = defaultdict(list)
    for mod, path in mods.items():
        tree = copy.deepcopy(parse(path))
        norm = _StatementNormaliser()
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for seq in _stmt_lists(fn):
                seq = [s for s in seq if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
                for i in range(len(seq) - window + 1):
                    w = seq[i:i + window]
                    span = w[-1].end_lineno - w[0].lineno + 1
                    if span < min_lines:
                        continue
                    h = hashlib.sha1("\n".join(norm(s) for s in w).encode()).hexdigest()[:12]
                    seen[h].append({"module": mod.removeprefix(PKG + "."), "function": fn.name,
                                    "lines": [w[0].lineno, w[-1].end_lineno]})
    out = []
    for h, occ in seen.items():
        funcs = {(o["module"], o["function"]) for o in occ}
        if len(funcs) > 1:
            out.append({"hash": h, "occurrences": occ})
    # merge overlapping windows into regions per function pair
    merged = defaultdict(list)
    for c in out:
        key = tuple(sorted({(o["module"], o["function"]) for o in c["occurrences"]}))
        merged[key].append(c)
    return [{"functions": [f"{m}.{f}" for m, f in key], "windows": len(v),
             "example": v[0]["occurrences"]} for key, v in sorted(merged.items(), key=lambda kv: -len(kv[1]))]


# ---------------------------------------------------------------- repeated expressions

def repeated_expressions(mods, min_chars: int = 40) -> list[dict]:
    """Identical expressions (as source text) of at least `min_chars` characters that occur in two or more modules:
    shared boilerplate and derived facts computed in more than one place."""
    where = defaultdict(list)
    for mod, path in mods.items():
        for node in ast.walk(parse(path)):
            if isinstance(node, (ast.Call, ast.BinOp, ast.Compare, ast.BoolOp, ast.Subscript, ast.ListComp)):
                text = ast.unparse(node)
                if len(text) >= min_chars and "\n" not in text:
                    where[text].append({"module": mod.removeprefix(PKG + "."), "line": node.lineno})
    rows = [{"expr": t, "modules": sorted({o["module"] for o in occ}), "n": len(occ), "where": occ}
            for t, occ in where.items() if len({o["module"] for o in occ}) >= 2]
    rows.sort(key=lambda r: (-len(r["modules"]), -len(r["expr"])))
    keep = []
    for r in rows:  # drop sub-expressions of a longer repeated expression with the same modules
        if not any(r["expr"] in k["expr"] and r["modules"] == k["modules"] for k in keep):
            keep.append(r)
    return keep


# ---------------------------------------------------------------- scoring paths

def scoring_paths(mods) -> dict:
    proba, engineered = [], []
    for mod, path in mods.items():
        tree = parse(path)
        for node in ast.walk(tree):
            is_call = isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            if is_call and node.func.attr == "predict_proba":
                arg = ast.unparse(node.args[0]) if node.args else ""
                proba.append({"module": mod.removeprefix(PKG + "."), "line": node.lineno, "arg": arg[:70],
                              "via_matrix": "matrix(" in arg})
            if isinstance(node, ast.Call):
                name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
                if name in ("engineer", "to_matrix") and not mod.endswith(".features"):
                    engineered.append({"module": mod.removeprefix(PKG + "."), "line": node.lineno,
                                       "call": ast.unparse(node)[:80]})
    return {"predict_proba_calls": proba, "engineer_or_to_matrix_outside_features": engineered}


# ---------------------------------------------------------------- artifact flow

READ_FUNCS = {"read_text", "read_bytes", "load", "read_parquet", "read_csv", "exists", "_load", "open", "stat"}
WRITE_FUNCS = {"write_text", "write_bytes", "dump", "to_parquet", "to_csv", "savefig", "to_json", "plot", "mkdir"}
ART = re.compile(r"^[\w.-]+\.(json|joblib|md|parquet|png|jsonl|html)$")


def _strings(expr, consts, args=None, foreign=None):
    """Artifact file names an expression can evaluate to: literals, f-strings, names bound to such expressions,
    argparse options whose default is one (`a.model`), and constants of other project modules (`monitor.X_PATH`)."""
    out = set()
    for n in ast.walk(expr):
        if isinstance(n, ast.Constant) and isinstance(n.value, str) and ART.match(n.value):
            out.add(n.value)
        elif isinstance(n, ast.Name) and n.id in consts:
            out |= consts[n.id]
        elif isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name):
            if foreign and (n.value.id, n.attr) in foreign:
                out |= foreign[(n.value.id, n.attr)]
            elif args and n.attr in args and n.value.id in ("a", "args"):
                out |= args[n.attr]
        elif isinstance(n, ast.JoinedStr):
            s = "".join(v.value if isinstance(v, ast.Constant) else "{}" for v in n.values)
            if re.search(r"\.(json|joblib|md|parquet|png)$", s):
                out.add(s)
    return out


def _path_like(expr) -> bool:
    """A path expression (`config.X / "a.json"`, a literal, an f-string, `Path(...)`, `str(<path>)`, a name), as opposed
    to a value computed from a path (`pd.read_parquet(path)`), which must not inherit the path's artifact name."""
    if isinstance(expr, (ast.BinOp, ast.Constant, ast.JoinedStr, ast.Name, ast.Attribute)):
        return True
    if isinstance(expr, ast.Call):
        fname = expr.func.attr if isinstance(expr.func, ast.Attribute) else getattr(expr.func, "id", "")
        return fname in ("Path", "str", "with_name", "with_suffix", "joinpath", "under_root")
    if isinstance(expr, ast.IfExp):
        return _path_like(expr.body) and _path_like(expr.orelse)
    return False


def _bindings(nodes, inherited=None) -> tuple[dict, dict]:
    """name -> artifact strings for every assignment of a path expression among `nodes` (walked recursively), and
    argparse dest -> artifact strings for every add_argument(default=<path>). `inherited` are the enclosing scope's."""
    consts = defaultdict(set, {k: set(v) for k, v in (inherited or {}).items()})
    args = defaultdict(set)
    for _ in range(2):  # second pass resolves names bound to names
        for root in nodes:
            for node in ast.walk(root):
                if isinstance(node, ast.Assign) and _path_like(node.value):
                    found = _strings(node.value, consts)
                    if found:
                        for t in node.targets:
                            for n in ast.walk(t):
                                if isinstance(n, ast.Name):
                                    consts[n.id] |= found
                elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                        and node.func.attr == "add_argument" and node.args and isinstance(node.args[0], ast.Constant):
                    for k in node.keywords:
                        if k.arg == "default":
                            found = _strings(k.value, consts)
                            if found:
                                args[str(node.args[0].value).lstrip("-").replace("-", "_")] |= found
    return consts, args


def _module_scope(tree) -> list:
    return [n for n in tree.body if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]


def _loader_names(tree) -> set[str]:
    """Names bound to an artifact loader instance (`art = Artifacts()`): calling them reads an artifact."""
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            f = node.value.func
            if (f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")) == "Artifacts":
                out |= {t.id for t in node.targets if isinstance(t, ast.Name)}
        elif isinstance(node, (ast.Assign,)) and isinstance(node.value, ast.Tuple):
            for t, v in zip(node.targets[0].elts if isinstance(node.targets[0], ast.Tuple) else [],
                            node.value.elts, strict=False):
                f = getattr(v, "func", None)
                if isinstance(t, ast.Name) and f is not None and getattr(f, "id", "") == "Artifacts":
                    out.add(t.id)
    return out


def _calls_io(nodes, consts, args, foreign, loaders=frozenset()) -> tuple[set, set]:
    reads, writes = set(), set()
    for root in nodes:
        for node in ast.walk(root):
            if not isinstance(node, ast.Call):
                continue
            fname = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")
            if isinstance(node.func, ast.Name) and node.func.id in loaders:
                fname = "_load"  # art("x.json") reads models/x.json
            recv = node.func.value if isinstance(node.func, ast.Attribute) else None
            if fname in ("load", "dump") and isinstance(recv, ast.Name) and recv.id == "json":
                continue
            if fname == "dump" and node.args:  # joblib.dump(obj, path): only the path argument is an output
                parts = node.args[1:] + [k.value for k in node.keywords]
            else:
                parts = [*node.args, *(k.value for k in node.keywords)] + ([recv] if recv is not None else [])
            found = set().union(*(_strings(p, consts, args, foreign) for p in parts)) if parts else set()
            if isinstance(node.func, ast.Name) and node.func.id in loaders and not found:
                found = {"<any json named in this module>"}  # art(n) with n from a table: resolved by the caller
            if fname in WRITE_FUNCS and fname != "mkdir":
                writes |= found
            elif fname in READ_FUNCS:
                reads |= found
    return reads, writes


def artifact_flow(mods) -> dict:
    """Per module: artifacts read, written, and both. Names are resolved per function scope (module-level path
    constants are visible everywhere), so a local `path` in main() does not leak into write_report()."""
    module_consts = {mod: _bindings(_module_scope(parse(path)))[0] for mod, path in mods.items()}
    flow = {}
    for mod, path in mods.items():
        tree = parse(path)
        foreign = {}
        for local, kind in _file_imports(tree, mods, mod, path.name == "__init__.py").items():
            if kind[0] == "module" and kind[1] in module_consts:
                for name, vals in module_consts[kind[1]].items():
                    if name.isupper():
                        foreign[(local, name)] = vals
        mc = module_consts[mod]
        loaders = _loader_names(tree)
        reads, writes = _calls_io(_module_scope(tree), mc, {}, foreign, loaders)
        for fn in tree.body:
            scopes = [fn] if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) else \
                [m for m in fn.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))] \
                if isinstance(fn, ast.ClassDef) else []
            for scope in scopes:
                consts, args = _bindings([scope], mc)
                r, w = _calls_io([scope], consts, args, foreign, loaders)
                reads |= r; writes |= w
        if "<any json named in this module>" in reads:
            reads.discard("<any json named in this module>")
            reads |= {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
                      and ART.match(n.value) and n.value.endswith(".json")}
        flow[mod.removeprefix(PKG + ".")] = {"reads": sorted(reads - writes), "writes": sorted(writes - reads),
                                             "reads_and_writes": sorted(reads & writes)}
    return flow


def make_targets() -> dict[str, list[str]]:
    text = (ROOT / "Makefile").read_text()
    targets = {}
    for m in re.finditer(r"^([\w-]+):([^\n=]*)\n((?:\t[^\n]*\n?)*)", text, flags=re.MULTILINE):
        targets[m.group(1)] = {"deps": m.group(2).split(), "recipe": m.group(3)}
    return targets


MAKE_TO_MODULE = {"attack": "adversarial", "calibrate": "calibration", "safety-evals": "safety_evals",
                  "thresholds": "thresholds", "model-card": "model_card", "threat-model": "threat_model",
                  "splits": "data", "data": None, "synth": "synth"}


def _expand(target, targets, seen=None) -> list[str]:
    seen = seen if seen is not None else []
    t = targets.get(target)
    if t is None:
        return seen
    for d in t["deps"]:
        _expand(d, targets, seen)
    if target not in seen:
        seen.append(target)
    return seen


PREREQUISITE = {"trust": {"data", "train", "evaluate", "tune", "synth"}, "all": {"synth", "tune"},
                "real": set()}


def order_hazards(flow) -> dict:
    targets = make_targets()
    writers = defaultdict(set)
    for mod, f in flow.items():
        for a in f["writes"] + f["reads_and_writes"]:
            writers[a].add(mod)
    out = {}
    for goal in ("trust", "real", "all"):
        seq = [s for s in _expand(goal, targets) if s != goal]
        mods_seq = [(s, MAKE_TO_MODULE.get(s, s.replace("-", "_"))) for s in seq]
        hazards, done = [], set()
        for step, mod in mods_seq:
            if mod is None or mod not in flow:
                continue
            for a in flow[mod]["reads"] + flow[mod]["reads_and_writes"]:
                ws = writers.get(a, set()) - {mod}
                if not ws:
                    continue
                later = [w for w in ws if w not in done and any(m == w for _, m in mods_seq)]
                never = [w for w in ws if not any(m == w for _, m in mods_seq)]
                if ws & done or ws & PREREQUISITE[goal] and not later:
                    continue  # written earlier in this goal, or a documented prerequisite of it
                hazards.append({"step": step, "module": mod, "reads": a, "kind": "read before a later step writes it"
                                if later else "never written by this goal",
                                "written_later_by": sorted(later), "written_outside_goal_by": sorted(never)})
            done.add(mod)
        out[goal] = {"order": [s for s, _ in mods_seq], "read_before_write": hazards}
    return out


# ---------------------------------------------------------------- test burden of import-time paths

MODULE_PATH_PATCH = re.compile(r'setattr\((?!config\b)\w+, "[A-Z_]*(PATH|DOCS)"')
CONFIG_PATCH = re.compile(r'setattr\(config, "[A-Z_]+')


def test_patch_burden(root: Path = ROOT) -> dict:
    """Lines in tests/ that redirect an import-time `<module>.<NAME>_PATH` constant by hand. Each exists only because
    the module computed its output path at import; a test that forgets one writes into the repository."""
    module_paths, config_paths = [], []
    for p in sorted((root / "tests").glob("*.py")):
        if p.name.startswith("test_sprint_"):
            continue  # this review's own tests
        for i, line in enumerate(p.read_text().splitlines(), 1):
            if MODULE_PATH_PATCH.search(line):
                module_paths.append(f"{p.name}:{i}")
            elif CONFIG_PATCH.search(line):
                config_paths.append(f"{p.name}:{i}")
    return {"module_path_patches": module_paths, "config_patches": config_paths}


# ---------------------------------------------------------------- driver

def run(out_dir: Path = OUT, src: Path = SRC) -> dict:
    mods = modules(src)
    edges = import_edges(mods)
    facts = graph_facts(mods, edges)
    mrows, frows = module_sizes(mods)
    files = {"src": list(mods.values()), "tests": sorted((ROOT / "tests").glob("*.py")),
             "scripts": sorted((ROOT / "scripts").rglob("*.py"))}
    defs = definitions(mods)
    refs = references(mods, files, defs)
    dead = dead_code(mods, defs, refs)
    it = import_time(mods)
    magic = magic_numbers(mods)
    errs = error_handling(mods)
    cl = clones(mods)
    rep = repeated_expressions(mods)
    sp = scoring_paths(mods)
    flow = artifact_flow(mods)
    hz = order_hazards(flow)
    burden = test_patch_burden()
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {"import_graph": {"edges": edges, **facts}, "modules": mrows,
               "functions": sorted(frows, key=lambda r: -r["complexity"]), "dead_code": dead, "import_time": it,
               "magic_numbers": magic, "error_handling": errs, "clones": cl, "repeated_expressions": rep,
               "scoring_paths": sp,
               "artifact_flow": {"modules": flow, "make_order": hz}, "test_patch_burden": burden}
    for k, v in results.items():
        (out_dir / f"{k}.json").write_text(json.dumps(v, indent=2, default=str) + "\n")
    fn_all = results["functions"]
    summary = {
        "modules": len(mods), "lines": sum(r["lines"] for r in mrows),
        "functions": len(fn_all),
        "import_edges_top": facts["top"]["edges"], "import_edges_all": facts["all"]["edges"],
        "cycles_top": facts["top"]["cycles"], "cycles_all": facts["all"]["cycles"],
        "top_fan_in": dict(list(facts["all"]["fan_in"].items())[:8]),
        "top_fan_out": dict(list(facts["all"]["fan_out"].items())[:8]),
        "upward_edges": len(facts["upward_edges"]),
        "measure_to_measure_edges": len(facts["measure_to_measure_edges"]),
        "functions_complexity_ge_15": sum(f["complexity"] >= 15 for f in fn_all),
        "functions_length_ge_60": sum(f["length"] >= 60 for f in fn_all),
        "top_complexity": [(f["module"].removeprefix(PKG + "."), f["function"], f["complexity"], f["length"])
                           for f in fn_all[:10]],
        "unreferenced_definitions": len(dead["unreferenced"]),
        "test_only_definitions": len(dead["referenced_only_by_tests"]),
        "module_level_path_bindings": sum(b["path"] for b in it["module_level_config_bindings"]),
        "modules_with_module_level_path_bindings": len({b["module"] for b in it["module_level_config_bindings"]
                                                        if b["path"]}),
        "test_lines_redirecting_module_paths": len(burden["module_path_patches"]),
        "definition_time_config_defaults": len(it["definition_time_defaults"]),
        "broad_excepts": sum(r["broad"] for r in errs),
        "clone_groups": len(cl),
        "repeated_expressions_in_3plus_modules": sum(len(r["modules"]) >= 3 for r in rep),
        "predict_proba_not_via_matrix": sum(not r["via_matrix"] for r in sp["predict_proba_calls"]),
        "engineer_calls_outside_features": len(sp["engineer_or_to_matrix_outside_features"]),
        "make_trust_read_before_write": len(hz["trust"]["read_before_write"]),
        "make_real_read_before_write": len(hz["real"]["read_before_write"]),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--src", default=str(SRC), help="the src/ folder to analyse (default: this checkout's)")
    a = p.parse_args()
    print(json.dumps(run(Path(a.out), Path(a.src)), indent=2, default=str))


if __name__ == "__main__":
    main()
