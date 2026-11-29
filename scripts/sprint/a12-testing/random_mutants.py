"""Held-out mutants drawn mechanically, after the new tests were written (sprint a12-testing).

The hand-written mutants M01-M24 were chosen first and the new tests were written to kill them, so a high score on
them is partly by construction. These mutants are drawn by a fixed rule instead, from every comparison, arithmetic
operator and small integer constant inside the functions on the decision path, and sampled with a fixed seed:

    <  <-> <=     >  <-> >=     == -> !=     + -> -     - -> +     * -> /     integer k -> k + 1

Each mutant replaces one whole source line (which must be unique in its file). `mutate.py --random N --seed S` runs
them; this module only enumerates and samples.
"""

import ast
import random
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
TARGETS = {  # file -> functions on the decision path
    "src/fraud_detection/sequence.py": {"add_history"},
    "src/fraud_detection/features.py": {"engineer", "matrix"},
    "src/fraud_detection/evaluate.py": {"tune_threshold", "test_metrics"},
    "src/fraud_detection/calibration.py": {"expected_calibration_error", "cost_threshold", "selective_table",
                                           "choose_band", "decide"},
    "src/fraud_detection/conformal.py": {"fit_quantiles", "prediction_sets", "decide", "evaluate"},
    "src/fraud_detection/predict.py": {"score"},
    "src/fraud_detection/monitor.py": {"score_hist", "_psi_from_hist", "build_reference", "check_features"},
    "src/fraud_detection/drift.py": {"psi", "temporal_split"},
    "src/fraud_detection/narrate.py": {"_numbers_in", "_allowed_numbers", "faithfulness_check"},
    "src/fraud_detection/data.py": {"split"},
    "src/fraud_detection/ood.py": {"choose_cutoff", "fit_envelope", "range_violations", "flag"},
}
SWAP = {ast.Lt: ("<", "<="), ast.LtE: ("<=", "<"), ast.Gt: (">", ">="), ast.GtE: (">=", ">"),
        ast.Eq: ("==", "!="), ast.Add: ("+", "-"), ast.Sub: ("-", "+"), ast.Mult: ("*", "/")}


def _split(line: str, node: ast.AST) -> tuple[str, str, str]:
    """(before, node text, after) on one line; ast column offsets count UTF-8 bytes, not characters."""
    b = line.encode()
    return (b[:node.col_offset].decode(), b[node.col_offset:node.end_col_offset].decode(),
            b[node.end_col_offset:].decode())


def _sites(rel: str, funcs: set[str]) -> list[tuple[str, str, str, str, str]]:
    text = (REPO / rel).read_text()
    lines = text.splitlines()
    out = []
    for fn in ast.walk(ast.parse(text)):
        if not (isinstance(fn, ast.FunctionDef) and fn.name in funcs):
            continue
        for node in ast.walk(fn):
            if isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant):
                continue  # docstrings
            ops = []
            if isinstance(node, ast.Compare):
                ops = [type(o) for o in node.ops]
            elif isinstance(node, ast.BinOp):
                ops = [type(node.op)]
            elif (isinstance(node, ast.Constant) and type(node.value) is int and node.lineno == node.end_lineno
                  and 0 <= node.value <= 100):
                line = lines[node.lineno - 1]
                pre, seg, post = _split(line, node)
                out.append((rel, fn.name, line, pre + str(node.value + 1) + post,
                            f"integer {seg} -> {node.value + 1}"))
                continue
            for op in ops:
                if op not in SWAP or node.lineno != node.end_lineno:
                    continue
                line = lines[node.lineno - 1]
                pre, seg, post = _split(line, node)
                a, b = SWAP[op]
                token = f" {a} "
                if seg.count(token) != 1:
                    continue  # ambiguous inside this expression
                out.append((rel, fn.name, line, pre + seg.replace(token, f" {b} ") + post,
                            f"'{a}' -> '{b}' in `{seg.strip()}`"))
    # one whole-line replacement per site, and the line must be unique in its file
    return [s for s in out if text.count(s[2]) == 1 and s[2] != s[3]]


def candidates() -> list[tuple[str, str, str, str, str]]:
    seen, out = set(), []
    for rel, funcs in TARGETS.items():
        for s in _sites(rel, funcs):
            if (s[0], s[3]) not in seen:
                seen.add((s[0], s[3]))
                out.append(s)
    return out


def sample(n: int, seed: int) -> list[tuple]:
    """Mutants in mutate.py's format: (id, file, [(old, new)], what, category)."""
    pool = candidates()
    picked = random.Random(seed).sample(pool, min(n, len(pool)))
    return [(f"R{i + 1:02d}", rel, [(old, new)], f"{fn}: {what}", "random")
            for i, (rel, fn, old, new, what) in enumerate(picked)]


if __name__ == "__main__":
    pool = candidates()
    print(f"{len(pool)} candidate sites")
    for m in sample(10, 0):
        print(m[0], m[1], m[3])
