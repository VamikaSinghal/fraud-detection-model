"""The staged experimental design.

Stage 1, singles: the baseline and each decision-time defense on its own, against every threat. Human review needs
something to review, so its single is the abstention band resolved by analysts. Because the review capacity is a
cap each cell tunes for its own resolution costs, two comparisons are reported: analysts on exactly the band
abstention chose for the step-up challenge ({B, h} against {B}: the two resolutions on one band), and abstention
re-tuned for analysts ({B, H} against {B}: what having analysts changes, band included); {B, H} is human review's
deployable single and is what the selection and the ranking against the baseline use. Three controls run beside the
singles: `c` (the baseline tuned on the more recent calibration partition), `a` (adversarial training with one
lever withheld from its red team) and `h` (above).

Stage 2, screening factorial: a 2^(9-2) fraction of the nine factors in 128 runs, resolution VI. Main effects are
clear of every interaction up to four factors and every two-factor interaction is clear of every other two- and
three-factor interaction; only three-factor interactions are aliased with each other. (A 64-run resolution IV fraction
was tried first: with one shared review budget, the interplay of deferral sources is a three-factor effect, and that
design confounded it with the two-factor interactions the study is about.) The fraction contains the baseline run.
The full design is 512 runs; testing all of them would invite the search over combinations the design avoids.

Stage 3, confirmation: on seeds the selection never saw, the baseline, the full stack, every leave-one-out ablation of
the full stack (all pre-specified), and the systems selected from screening seeds (best single, best screened run,
minimal combination: the factors whose main effect was beneficial). Selection never sees the confirmation seeds, so
those estimates are free of the winner's curse, except where a dataset is one fixed file (ULB), which the reports flag.
"""

import itertools

import numpy as np

from fraud_detection.defenses.system import FACTORS

# base factors of the fraction, and generated factors as (sign, product of base factors); signs keep the baseline
BASE = ("A", "R", "C", "S", "B", "Q", "E")
GENERATORS = {"O": (1, ("A", "C", "S", "Q", "E")), "H": (1, ("R", "C", "B", "Q", "E"))}


def factorial() -> tuple[list[frozenset], np.ndarray]:
    """The 128 runs as factor sets, and the +-1 design matrix (runs x FACTORS)."""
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


def reference(f: str) -> frozenset:
    """What a single defense is compared with: the baseline, except human review against the same band without it."""
    return frozenset({"B"}) if f == "H" else frozenset()


def prespecified() -> dict[str, list[frozenset]]:
    runs, _ = factorial()
    full = frozenset(FACTORS)
    return {"baseline": [frozenset()], "singles": [single(f) for f in FACTORS] + [frozenset({"B"})],
            "controls": [frozenset({"c"}), frozenset({"a"}), frozenset({"B", "h"})], "factorial": runs, "full": [full],
            "leave_one_out": [full - {f} for f in FACTORS]}


def all_cells(extra: list[frozenset] = ()) -> list[frozenset]:
    seen, out = set(), []
    for group in [*prespecified().values(), list(extra)]:
        for c in group:
            if c not in seen:
                seen.add(c)
                out.append(c)
    return out
