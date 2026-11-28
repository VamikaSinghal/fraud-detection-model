"""The staged experimental design.

Stage 1, singles: the baseline and each decision-time defense on its own, against every threat. Human review needs
something to review, so its single is the abstention band resolved by humans ({B, H}); abstention alone ({B}) is
resolved by the automated step-up challenge.

Stage 2, screening factorial: a 2^(9-3) fraction of the nine factors in 64 runs, resolution IV. Main effects are
clear of every two-factor interaction; of the 36 two-factor interactions, 30 are clear of each other and 6 are aliased
in three pairs (A×R = S×H, A×S = R×H, A×H = R×S), chosen so that the likely interactions (calibration with conformal
sets, the deferral sources with each other and with human review) are all clear. The fraction contains the baseline
run (every factor off). The full design is 512 runs; testing all of them would invite exactly the search over
combinations the design is meant to avoid.

Stage 3, confirmation: on seeds the selection never saw, the baseline, the full stack, every leave-one-out ablation of
the full stack (all pre-specified), and the systems selected from stages 1 and 2 (best single, best screened run, and
the minimal combination: the factors whose main effect was beneficial). Selection uses screening seeds only, so the
confirmation estimates are free of the winner's curse that selection on the same data would cause.
"""

import itertools

import numpy as np

from fraud_detection.defenses.system import FACTORS

# base factors of the fraction, and generated factors as (sign, product of base factors)
BASE = ("A", "C", "B", "R", "Q", "E")
GENERATORS = {"O": (-1, ("A", "C", "B", "R")), "S": (-1, ("A", "B", "Q", "E")), "H": (-1, ("B", "R", "Q", "E"))}


def factorial() -> tuple[list[frozenset], np.ndarray]:
    """The 64 runs as factor sets, and the +-1 design matrix (runs x FACTORS)."""
    runs, rows = [], []
    for levels in itertools.product((-1, 1), repeat=len(BASE)):
        x = dict(zip(BASE, levels, strict=True))
        for f, (sign, word) in GENERATORS.items():
            x[f] = sign * int(np.prod([x[w] for w in word]))
        rows.append([x[f] for f in FACTORS])
        runs.append(frozenset(f for f in FACTORS if x[f] == 1))
    return runs, np.array(rows)


def defining_relation() -> list[tuple[int, frozenset]]:
    """Every word of the defining relation with its sign: products of the generator words."""
    words = [(sign, frozenset(word) | {f}) for f, (sign, word) in GENERATORS.items()]
    out = []
    for r in range(1, len(words) + 1):
        for combo in itertools.combinations(words, r):
            sign, letters = 1, frozenset()
            for s, w in combo:
                sign *= s
                letters = letters ^ w
            out.append((sign, letters))
    return out


def resolution() -> int:
    return min(len(w) for _, w in defining_relation())


def aliases(effect: frozenset) -> list[frozenset]:
    """Main effects and two-factor interactions aliased with `effect` (excluding itself)."""
    out = []
    for _, w in defining_relation():
        other = effect ^ w
        if 1 <= len(other) <= 2:
            out.append(other)
    return out


def effects() -> list[frozenset]:
    mains = [frozenset({f}) for f in FACTORS]
    pairs = [frozenset(p) for p in itertools.combinations(FACTORS, 2)]
    return mains + pairs


def contrast(X: np.ndarray, effect: frozenset) -> np.ndarray:
    """Weights over runs whose dot product with the run responses is the effect estimate (mean at + minus mean
    at -, with interactions on the product column)."""
    col = np.prod([X[:, FACTORS.index(f)] for f in effect], axis=0)
    return col / (len(X) / 2)


def single(f: str) -> frozenset:
    return frozenset({"B", "H"}) if f == "H" else frozenset({f})


def prespecified() -> dict[str, list[frozenset]]:
    runs, _ = factorial()
    full = frozenset(FACTORS)
    return {"baseline": [frozenset()], "singles": [single(f) for f in FACTORS], "factorial": runs,
            "full": [full], "leave_one_out": [full - {f} for f in FACTORS]}


def all_cells(extra: list[frozenset] = ()) -> list[frozenset]:
    seen, out = set(), []
    for group in [*prespecified().values(), list(extra)]:
        for c in group:
            if c not in seen:
                seen.add(c)
                out.append(c)
    return out
