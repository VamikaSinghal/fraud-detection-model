"""Research dashboard: one self-contained HTML page of every generated experiment result, with its uncertainty.

The question it answers: what has actually been measured, on which data, with how much uncertainty, and by which
code? It reads only files that the pipeline and the experiments wrote:

- `experiments/registry/<study>/*.json` (records written by `fraud_detection.tracking.record`)
- `experiments/baseline/*/snapshot.json` (baseline snapshots: the pipeline re-run from a clean checkout)
- `models/confidence.json` and `models/test_metrics.json` (headline intervals and per-model test metrics)
- `benchmarks/results/<run>/within.json` (the multi-dataset benchmark)
- `experiments/results/orchestrator/*.csv` (training-size, prevalence and cost-ratio sweeps)
- `docs/autonomous_sprint_results.json` (sprint findings and verification verdicts)

Nothing is hardcoded. A section whose source is missing says so; a point without an interval is labelled "no
interval". Charts are inline SVG with a table beside each, so the page works offline, in dark mode, and without
relying on color (every mark has a text label and a hover title). What it does not do: compute or re-run anything.
"""

from __future__ import annotations

import argparse
import html
import json
import math
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from fraud_detection import config, tracking

NATURE_SLOT = {"synthetic": 1, "synthetic-from-real": 2, "real-anonymized": 3}

CSS = """
.viz-root { color-scheme: light; --surface: #fcfcfb; --card: #f4f4f2; --line: #e2e1dc; --grid: #ecebe7;
  --text-primary: #0b0b0b; --text-secondary: #52514e; --text-muted: #77766f; --accent: #2a78d6;
  --series-1: #2a78d6; --series-2: #eb6834; --series-3: #1baf7a; --neutral: #8a8984; }
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) .viz-root { color-scheme: dark; --surface: #1a1a19; --card: #232322;
    --line: #363633; --grid: #2b2b29; --text-primary: #f0efec; --text-secondary: #c3c2b7; --text-muted: #9a998f;
    --accent: #3987e5; --series-1: #3987e5; --series-2: #d95926; --series-3: #199e70; --neutral: #8f8e86; }
}
:root[data-theme="dark"] .viz-root { color-scheme: dark; --surface: #1a1a19; --card: #232322; --line: #363633;
  --grid: #2b2b29; --text-primary: #f0efec; --text-secondary: #c3c2b7; --text-muted: #9a998f; --accent: #3987e5;
  --series-1: #3987e5; --series-2: #d95926; --series-3: #199e70; --neutral: #8f8e86; }
* { box-sizing: border-box; }
body { margin: 0; }
.viz-root { background: var(--surface); color: var(--text-primary); min-height: 100vh;
  font: 15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
main { max-width: 1120px; margin: 0 auto; padding: 28px 16px 80px; }
header { border-bottom: 1px solid var(--line); padding-bottom: 14px; margin-bottom: 8px; }
h1 { font-size: 26px; margin: 0 0 6px; } h2 { font-size: 20px; margin: 36px 0 8px; border-bottom: 1px solid var(--line);
  padding-bottom: 6px; } h3 { font-size: 16px; margin: 22px 0 6px; }
.meta, .note { color: var(--text-secondary); font-size: 13px; }
.banner { background: var(--card); border: 1px solid var(--line); border-radius: 8px; padding: 10px 14px;
  margin: 12px 0; font-size: 14px; }
.missing { color: var(--text-muted); font-style: italic; }
.pair { display: grid; grid-template-columns: minmax(0, 3fr) minmax(0, 2fr); gap: 18px; align-items: start; }
@media (max-width: 860px) { .pair { grid-template-columns: 1fr; } }
.wrap { overflow-x: auto; max-width: 100%; }
table { border-collapse: collapse; font-size: 12.5px; margin: 8px 0; }
th, td { border: 1px solid var(--line); padding: 4px 8px; text-align: left; vertical-align: top; }
th { background: var(--card); color: var(--text-secondary); font-weight: 600; }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
svg { max-width: 100%; height: auto; display: block; }
svg text { fill: var(--text-secondary); font-size: 11px; }
svg .label { fill: var(--text-primary); font-size: 12px; }
svg .axis { stroke: var(--line); stroke-width: 1; } svg .gridline { stroke: var(--grid); stroke-width: 1; }
svg .whisker { stroke-width: 2; stroke-linecap: round; }
svg .dot { stroke: var(--surface); stroke-width: 2; }
.legend { display: flex; gap: 14px; flex-wrap: wrap; font-size: 12.5px; color: var(--text-secondary); margin: 4px 0; }
.swatch { display: inline-block; width: 10px; height: 10px; border-radius: 5px; margin-right: 5px;
  vertical-align: -1px; }
code { background: var(--card); border: 1px solid var(--line); border-radius: 4px; padding: 0 4px; font-size: 12px; }
a { color: var(--accent); }
"""


def _esc(x) -> str:
    return html.escape("" if x is None else str(x))


def _fmt(x, digits=4) -> str:
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "n/a"
    if isinstance(x, bool):
        return str(x)
    if isinstance(x, int):
        return f"{x:,}"
    if isinstance(x, float):
        return f"{x:.{digits}g}" if abs(x) < 1e-3 and x != 0 else f"{x:.{digits}f}".rstrip("0").rstrip(".")
    return str(x)


def table(columns: list[str], rows: list[list], numeric: set[int] | None = None) -> str:
    numeric = numeric or set()
    head = "".join(f"<th>{_esc(c)}</th>" for c in columns)
    body = "".join(
        "<tr>" + "".join(f'<td class="num">{_esc(_fmt(v))}</td>' if i in numeric else f"<td>{_esc(_fmt(v))}</td>"
                         for i, v in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def _ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if hi <= lo:
        return [lo]
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=raw)
    start = math.ceil(lo / step) * step
    out, v = [], start
    while v <= hi + 1e-12:
        out.append(round(v, 12))
        v += step
    return out


def interval_chart(rows: list[dict], x_label: str, width: int = 660) -> str:
    """Dot-and-whisker chart: one row per estimate (label, value, lo, hi, slot). Rows without an interval are drawn
    as a dot and labelled 'no interval' in their hover title."""
    rows = [r for r in rows if r.get("value") is not None and math.isfinite(r["value"])]
    if not rows:
        return '<p class="missing">nothing to plot</p>'
    longest = max(len(str(r["label"])) for r in rows)
    lab_w, pad_r, row_h, top = min(max(120, int(longest * 6.6) + 16), 360), 24, 26, 10
    vals = [r["value"] for r in rows] + [v for r in rows for v in (r.get("lo"), r.get("hi")) if v is not None]
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or abs(hi) or 1.0
    lo, hi = lo - 0.06 * span, hi + 0.06 * span
    plot_w = width - lab_w - pad_r
    height = top + row_h * len(rows) + 34

    def x(v):
        return lab_w + (v - lo) / (hi - lo) * plot_w

    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(x_label)}">']
    for t in _ticks(lo, hi):
        parts.append(f'<line class="gridline" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top}" y2="{height - 30}"/>')
        parts.append(f'<text x="{x(t):.1f}" y="{height - 16}" text-anchor="middle">{_esc(_fmt(t, 3))}</text>')
    parts.append(f'<text x="{lab_w + plot_w / 2:.1f}" y="{height - 2}" text-anchor="middle">{_esc(x_label)}</text>')
    for i, r in enumerate(rows):
        y = top + row_h * i + row_h / 2
        color = f"var(--series-{r.get('slot', 1)})" if r.get("slot") else "var(--neutral)"
        has_ci = r.get("lo") is not None and r.get("hi") is not None
        tip = f"{r['label']}: {_fmt(r['value'])}" + (f" [{_fmt(r['lo'])}, {_fmt(r['hi'])}]" if has_ci else
                                                       " (no interval)")
        parts.append(f'<g><title>{_esc(tip)}</title>')
        parts.append(f'<text class="label" x="{lab_w - 8}" y="{y + 4:.1f}" text-anchor="end">{_esc(r["label"])}</text>')
        if has_ci:
            parts.append(f'<line class="whisker" x1="{x(r["lo"]):.1f}" x2="{x(r["hi"]):.1f}" y1="{y:.1f}" '
                         f'y2="{y:.1f}" stroke="{color}"/>')
        parts.append(f'<circle class="dot" cx="{x(r["value"]):.1f}" cy="{y:.1f}" r="5" fill="{color}"/>')
        parts.append(f'<rect x="{lab_w}" y="{y - row_h / 2:.1f}" width="{plot_w}" height="{row_h}" '
                     'fill="transparent"/>')
        parts.append("</g>")
    parts.append("</svg>")
    return "".join(parts)


def dumbbell_chart(rows: list[dict], name_a: str, name_b: str, x_label: str, width: int = 660) -> str:
    """Two estimates per row (a in series slot 1, b in slot 2) joined by a neutral line, e.g. tuned vs default."""
    rows = [r for r in rows if r.get("a") is not None and r.get("b") is not None]
    if not rows:
        return '<p class="missing">nothing to plot</p>'
    longest = max(len(str(r["label"])) for r in rows)
    lab_w, pad_r, row_h, top = min(max(120, int(longest * 6.6) + 16), 360), 24, 22, 10
    vals = [v for r in rows for v in (r["a"], r["b"])]
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or abs(hi) or 1.0
    lo, hi = lo - 0.06 * span, hi + 0.06 * span
    plot_w = width - lab_w - pad_r
    height = top + row_h * len(rows) + 34

    def x(v):
        return lab_w + (v - lo) / (hi - lo) * plot_w

    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(x_label)}">']
    for t in _ticks(lo, hi):
        parts.append(f'<line class="gridline" x1="{x(t):.1f}" x2="{x(t):.1f}" y1="{top}" y2="{height - 30}"/>')
        parts.append(f'<text x="{x(t):.1f}" y="{height - 16}" text-anchor="middle">{_esc(_fmt(t, 3))}</text>')
    parts.append(f'<text x="{lab_w + plot_w / 2:.1f}" y="{height - 2}" text-anchor="middle">{_esc(x_label)}</text>')
    for i, r in enumerate(rows):
        y = top + row_h * i + row_h / 2
        tip = f"{r['label']}: {name_a} {_fmt(r['a'])}, {name_b} {_fmt(r['b'])}, difference {_fmt(r['a'] - r['b'])}"
        parts.append(f"<g><title>{_esc(tip)}</title>")
        parts.append(f'<text class="label" x="{lab_w - 8}" y="{y + 4:.1f}" text-anchor="end">{_esc(r["label"])}</text>')
        parts.append(f'<line x1="{x(r["b"]):.1f}" x2="{x(r["a"]):.1f}" y1="{y:.1f}" y2="{y:.1f}" '
                     'stroke="var(--neutral)" stroke-width="2"/>')
        parts.append(f'<circle class="dot" cx="{x(r["b"]):.1f}" cy="{y:.1f}" r="5" fill="var(--series-2)"/>')
        parts.append(f'<circle class="dot" cx="{x(r["a"]):.1f}" cy="{y:.1f}" r="5" fill="var(--series-1)"/>')
        parts.append(f'<rect x="{lab_w}" y="{y - row_h / 2:.1f}" width="{plot_w}" height="{row_h}" '
                     'fill="transparent"/></g>')
    parts.append("</svg>")
    return "".join(parts)


def line_chart(series: dict[str, list[tuple]], x_label: str, y_label: str, log_x: bool = False,
               width: int = 640, height: int = 260) -> str:
    """Lines with error bars. `series` maps a name to [(x, y, lo, hi)]; lo/hi may be None. One y-axis only."""
    pts = [(x, y, lo, hi) for s in series.values() for (x, y, lo, hi) in s if y is not None]
    if not pts:
        return '<p class="missing">nothing to plot</p>'
    names = list(series)
    left, right, top, bottom = 56, (int(max(len(n) for n in names) * 6.6) + 24) if len(names) > 1 else 20, 12, 40
    xs = [math.log10(p[0]) if log_x else p[0] for p in pts]
    ys = [v for p in pts for v in (p[1], p[2], p[3]) if v is not None]
    x0, x1 = min(xs), max(xs)
    y0, y1 = min(ys), max(ys)
    yspan = (y1 - y0) or abs(y1) or 1.0
    y0, y1 = y0 - 0.08 * yspan, y1 + 0.08 * yspan
    pw, ph = width - left - right, height - top - bottom

    def sx(v):
        v = math.log10(v) if log_x else v
        return left + ((v - x0) / ((x1 - x0) or 1)) * pw

    def sy(v):
        return top + (1 - (v - y0) / ((y1 - y0) or 1)) * ph

    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(y_label)} by {_esc(x_label)}">']
    for t in _ticks(y0, y1):
        parts.append(f'<line class="gridline" x1="{left}" x2="{left + pw}" y1="{sy(t):.1f}" y2="{sy(t):.1f}"/>')
        parts.append(f'<text x="{left - 6}" y="{sy(t) + 4:.1f}" text-anchor="end">{_esc(_fmt(t, 3))}</text>')
    for xv in sorted({p[0] for p in pts}):
        parts.append(f'<text x="{sx(xv):.1f}" y="{top + ph + 16}" text-anchor="middle">{_esc(_fmt(xv, 3))}</text>')
    parts.append(f'<line class="axis" x1="{left}" x2="{left + pw}" y1="{top + ph}" y2="{top + ph}"/>')
    parts.append(f'<text x="{left + pw / 2:.1f}" y="{height - 4}" text-anchor="middle">{_esc(x_label)}</text>')
    parts.append(f'<text x="12" y="{top + ph / 2:.1f}" transform="rotate(-90 12 {top + ph / 2:.1f})" '
                 f'text-anchor="middle">{_esc(y_label)}</text>')
    end_labels = []
    for k, (name, s) in enumerate(series.items(), start=1):
        color = f"var(--series-{min(k, 3)})"
        s = sorted((p for p in s if p[1] is not None), key=lambda p: p[0])
        if len(s) > 1:
            d = " ".join(f"{'M' if i == 0 else 'L'}{sx(p[0]):.1f},{sy(p[1]):.1f}" for i, p in enumerate(s))
            parts.append(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2"/>')
        for (xv, yv, lo, hi) in s:
            tip = f"{name}: {_fmt(yv)} at {x_label} {_fmt(xv)}"
            tip += f" [{_fmt(lo)}, {_fmt(hi)}]" if lo is not None else ""
            parts.append(f"<g><title>{_esc(tip)}</title>")
            if lo is not None and hi is not None:
                parts.append(f'<line class="whisker" x1="{sx(xv):.1f}" x2="{sx(xv):.1f}" y1="{sy(lo):.1f}" '
                             f'y2="{sy(hi):.1f}" stroke="{color}"/>')
            parts.append(f'<circle class="dot" cx="{sx(xv):.1f}" cy="{sy(yv):.1f}" r="5" fill="{color}"/>')
            parts.append(f'<circle cx="{sx(xv):.1f}" cy="{sy(yv):.1f}" r="12" fill="transparent"/></g>')
        if len(series) > 1 and s:
            end_labels.append([sy(s[-1][1]) + 4, sx(s[-1][0]) + 10, name])
    end_labels.sort()
    for i in range(1, len(end_labels)):  # keep direct labels at least 14px apart
        end_labels[i][0] = max(end_labels[i][0], end_labels[i - 1][0] + 14)
    for y_lab, x_lab, name in end_labels:
        parts.append(f'<text class="label" x="{x_lab:.1f}" y="{y_lab:.1f}">{_esc(name)}</text>')
    parts.append("</svg>")
    return "".join(parts)


def legend(items: list[tuple[str, int]]) -> str:
    return '<div class="legend">' + "".join(
        f'<span><span class="swatch" style="background: var(--series-{slot})"></span>{_esc(name)}</span>'
        for name, slot in items) + "</div>"


# ---- sections ---------------------------------------------------------------------------------------------------

def section_baseline(root: Path) -> str:
    snaps = sorted((root / "experiments" / "baseline").glob("*/snapshot.json"))
    if not snaps:
        return '<h2 id="baseline">Baseline</h2><p class="missing">No baseline snapshot in experiments/baseline/.</p>'
    s = json.loads(snaps[-1].read_text())
    steps = sorted(s.get("steps", []), key=lambda r: -r["seconds"])[:12]
    test = (s.get("metrics") or {}).get("test") or {}
    rows = [[m, v.get("pr_auc"), v.get("roc_auc"), v.get("precision"), v.get("recall"), v.get("threshold"),
             v.get("tp"), v.get("fp"), v.get("fn")] for m, v in test.items()]
    out = [f'<h2 id="baseline">Baseline ({_esc(snaps[-1].parent.name)})</h2>',
           f'<p class="note">Code commit <code>{_esc(str(s.get("code_commit", ""))[:12])}</code>. Tests: '
           f'{_esc(s.get("tests"))}. Pipeline time {_esc(s.get("total_seconds"))} s.</p>']
    for f in s.get("findings", []):
        out.append(f'<p class="note">- {_esc(f)}</p>')
    out.append("<h3>Test metrics by model (single run, random split)</h3>")
    out.append(table(["model", "PR-AUC", "ROC-AUC", "precision", "recall", "threshold", "TP", "FP", "FN"], rows,
                     numeric=set(range(1, 9))))
    out.append("<h3>Slowest pipeline steps</h3>")
    out.append(table(["step", "seconds", "peak RSS (MB)", "exit"],
                     [[r["step"], r["seconds"], r["peak_rss_mb"], r["exit_code"]] for r in steps], numeric={1, 2, 3}))
    return "".join(out)


def section_headline(root: Path) -> str:
    p = root / "models" / "confidence.json"
    out = ['<h2 id="headline">Headline uncertainty</h2>']
    if not p.exists():
        return out[0] + '<p class="missing">models/confidence.json not found; run fraud-confidence.</p>'
    c = json.loads(p.read_text())
    rows = [{"label": r["metric"], "value": r["point"], "lo": r["ci_lo"], "hi": r["ci_hi"], "slot": 1}
            for r in c.get("summary", []) if r["metric"] != "fpr"]
    seed_rows = [{"label": f"training seed {r['seed']}", "value": r["test_pr_auc"], "slot": 2}
                 for r in c.get("seeds", [])]
    headline = next((r for r in c.get("summary", []) if r["metric"] == "pr_auc"), None)
    if seed_rows and headline:
        seed_rows.insert(0, {"label": f"reported model (seed {config.SEED})", "value": headline["point"], "slot": 1})
    out.append(f'<p class="note">{c.get("n_test", "?"):,} test rows, {c.get("n_frauds", "?")} frauds, '
               f'{c.get("boot", "?")} bootstrap resamples (percentile 95% intervals over test rows, model fixed).</p>')
    tbl = table(["metric", "point", "low", "high"], [[r["label"], r["value"], r["lo"], r["hi"]] for r in rows],
                numeric={1, 2, 3})
    out.append('<div class="pair"><div>' + interval_chart(rows, "value (95% bootstrap interval)") + "</div><div>" + tbl
               + "</div></div>")
    if seed_rows:
        out.append("<h3>Test PR-AUC when the same model is retrained with other seeds</h3>")
        out.append('<div class="pair"><div>' + interval_chart(seed_rows, "test PR-AUC (no interval: one run per seed)")
                   + "</div><div>" + table(["seed", "test PR-AUC"], [[r["label"], r["value"]] for r in seed_rows],
                                           numeric={1}) + "</div></div>")
    out.append(section_seed_tuning(root))
    return "".join(out)


def section_seed_tuning(root: Path) -> str:
    """Tuned vs default configuration over many training seeds (experiments/results/orchestrator/seed_optimism.csv)."""
    df = _csv(root / "experiments" / "results" / "orchestrator" / "seed_optimism.csv")
    if df is None:
        return '<p class="missing">seed-conditioned tuning experiment not run</p>'
    wide = df.pivot(index="seed", columns="config", values="test_pr_auc").sort_values("tuned", ascending=False)
    rows = [{"label": f"seed {seed}" + (" (reported)" if seed == config.SEED else ""), "a": float(r["tuned"]),
             "b": float(r["default"])} for seed, r in wide.iterrows()]
    others = wide.drop(index=config.SEED, errors="ignore")
    gain = others["tuned"] - others["default"]
    note = (f'<p class="note">{len(wide)} training seeds on the same data and test split. Tuned configuration: mean '
            f'{others["tuned"].mean():.4f}, sd {others["tuned"].std(ddof=1):.4f} over the {len(others)} seeds other '
            f"than the reported one; the reported seed ranks "
            f'{int((wide["tuned"] > wide.loc[config.SEED, "tuned"]).sum()) + 1} of {len(wide)}. Tuning gain over '
            f"the default configuration, paired by seed: mean {gain.mean():+.4f}, positive on {int((gain > 0).sum())} "
            f"of {len(gain)} seeds.</p>") if config.SEED in wide.index else ""
    chart = dumbbell_chart(rows, "tuned", "default", "test PR-AUC (one run per seed)")
    return ("<h3>Tuned vs default configuration across training seeds</h3>" + legend([("tuned", 1), ("default", 2)])
            + note + '<div class="pair"><div>' + chart + "</div><div>"
            + table(["seed", "tuned", "default", "gain"], [[s, r["tuned"], r["default"], r["tuned"] - r["default"]]
                                                          for s, r in wide.iterrows()], numeric={1, 2, 3})
            + "</div></div>")


def _csv(p: Path) -> pd.DataFrame | None:
    return pd.read_csv(p) if p.exists() else None


def section_sensitivity(root: Path) -> str:
    d = root / "experiments" / "results" / "orchestrator"
    out = ['<h2 id="sensitivity">Sensitivity sweeps</h2>',
           '<p class="note">Mean across seeds with error bars of one standard deviation (seed-to-seed spread, not a '
           "confidence interval). Operating points chosen on validation.</p>"]
    size = _csv(d / "size_sweep_summary.csv")
    if size is not None:
        series = {"test PR-AUC": [(r.frac, r.pr_auc_mean, r.pr_auc_mean - r.pr_auc_sd, r.pr_auc_mean + r.pr_auc_sd)
                                  for r in size.itertuples()],
                  "recall at val threshold": [(r.frac, r.recall_mean, r.recall_mean - r.recall_sd,
                                               r.recall_mean + r.recall_sd) for r in size.itertuples()]}
        out.append("<h3>Training-set size</h3>" + legend([("test PR-AUC", 1), ("recall at validation threshold", 2)]))
        out.append('<div class="pair"><div>' + line_chart(series, "fraction of training split", "score") +
                   "</div><div>" + table(["fraction", "PR-AUC mean", "sd", "recall mean", "sd"],
                                         [[r.frac, r.pr_auc_mean, r.pr_auc_sd, r.recall_mean, r.recall_sd]
                                          for r in size.itertuples()], numeric={0, 1, 2, 3, 4}) + "</div></div>")
    else:
        out.append('<p class="missing">training-size sweep not run</p>')
    prev = _csv(d / "prevalence_sweep_summary.csv")
    if prev is not None:
        for metric, label in (("pr_auc", "test PR-AUC"), ("roc_auc", "test ROC-AUC"), ("recall", "recall")):
            series = {label: [(r.fraud_rate, getattr(r, f"{metric}_mean"),
                               getattr(r, f"{metric}_mean") - getattr(r, f"{metric}_sd"),
                               getattr(r, f"{metric}_mean") + getattr(r, f"{metric}_sd")) for r in prev.itertuples()]}
            out.append(f"<h3>Fraud prevalence: {label}</h3>" + line_chart(series, "fraud rate (log scale)", label,
                                                                          log_x=True))
        out.append(table(["fraud rate", "PR-AUC mean", "sd", "ROC-AUC mean", "sd", "recall mean", "sd"],
                         [[r.fraud_rate, r.pr_auc_mean, r.pr_auc_sd, r.roc_auc_mean, r.roc_auc_sd, r.recall_mean,
                           r.recall_sd] for r in prev.itertuples()], numeric=set(range(7))))
    else:
        out.append('<p class="missing">prevalence sweep not run</p>')
    cost = _csv(d / "cost_sweep.csv")
    if cost is not None:
        series = {"recall": [(r.cost_ratio, r.recall, None, None) for r in cost.itertuples()],
                  "precision": [(r.cost_ratio, r.precision, None, None) for r in cost.itertuples()]}
        out.append("<h3>False-negative : false-positive cost ratio</h3>" + legend([("recall", 1), ("precision", 2)]))
        out.append('<div class="pair"><div>' + line_chart(series, "cost ratio FN:FP (log scale)", "test score",
                                                          log_x=True) + "</div><div>" +
                   table(["ratio", "threshold", "recall", "precision", "alert rate", "TP", "FP", "FN"],
                         [[r.cost_ratio, r.threshold, r.recall, r.precision, r.alert_rate, r.tp, r.fp, r.fn]
                          for r in cost.itertuples()], numeric=set(range(8))) + "</div></div>")
    else:
        out.append('<p class="missing">cost-ratio sweep not run</p>')
    return "".join(out)


def section_benchmark(root: Path) -> str:
    runs = sorted((root / "benchmarks" / "results").glob("*/within.json"))
    runs = [r for r in runs if r.parent.name != "smoke"]
    out = ['<h2 id="benchmark">Multi-dataset benchmark</h2>']
    if not runs:
        return out[0] + '<p class="missing">No benchmark results in benchmarks/results/.</p>'
    rows = json.loads(runs[-1].read_text())
    df = pd.DataFrame(rows)
    df = df[df["featureset"] == "native"]
    out.append(f'<p class="note">Run <code>{_esc(runs[-1].parent.name)}</code>: native features, one row per dataset, '
               "split and seed; 95% bootstrap intervals over test rows. Colors mark what the data is, not "
               "quality.</p>")
    out.append(legend([(k, v) for k, v in NATURE_SLOT.items()]))
    chart_rows = []
    for r in df.sort_values(["nature", "dataset", "split", "seed"]).itertuples():
        ci = r.pr_auc_ci95 if isinstance(r.pr_auc_ci95, list) else [None, None]
        chart_rows.append({"label": f"{r.dataset} / {r.split} / seed {int(r.seed)}", "value": r.pr_auc, "lo": ci[0],
                           "hi": ci[1], "slot": NATURE_SLOT.get(r.nature, 1)})
    out.append(interval_chart(chart_rows, "test PR-AUC (95% interval)", width=720))
    out.append(table(["dataset", "nature", "split", "seed", "test rows", "frauds", "PR-AUC", "ROC-AUC", "recall"],
                     [[r.dataset, r.nature, r.split, int(r.seed), int(r.n), int(r.frauds), r.pr_auc, r.roc_auc,
                       r.recall] for r in df.itertuples()], numeric={3, 4, 5, 6, 7, 8}))
    return "".join(out)


def section_registry(records: list[dict]) -> str:
    out = ['<h2 id="registry">Experiment registry</h2>']
    if not records:
        return out[0] + '<p class="missing">No records in experiments/registry/.</p>'
    rows = []
    for r in records:
        problems = tracking.validate(r)
        errors = [p for p in problems if not p.startswith("warning:")]
        status = "complete" if not problems else ("incomplete: " + "; ".join(errors)) if errors else "; ".join(
            p.removeprefix("warning: ") for p in problems)
        rows.append([r.get("study"), r.get("name"), r.get("dataset"), r.get("model"), r.get("attack"),
                     r.get("defense"), ",".join(map(str, r.get("seeds") or [])), len(r.get("metrics") or {}),
                     len(r.get("ci") or {}), r.get("runtime_s"), ((r.get("git") or {}).get("commit") or "")[:8],
                     status])
    out.append(f'<p class="note">{len(records)} records from {len({r.get("study") for r in records})} studies. '
               "Provenance status from tracking.validate.</p>")
    out.append(table(["study", "name", "dataset", "model", "attack", "defense", "seeds", "metrics", "intervals",
                      "runtime s", "commit", "provenance"], rows, numeric={7, 8, 9}))
    return "".join(out)


def section_studies(records: list[dict]) -> str:
    out = ['<h2 id="studies">Results with intervals, by study</h2>',
           '<p class="note">Every metric that a record stored with an interval. Points without intervals are listed in '
           "the registry table above, not plotted here.</p>"]
    any_ci = False
    for study in sorted({r.get("study") for r in records}):
        rows = []
        for r in records:
            if r.get("study") != study:
                continue
            for metric, ci in (r.get("ci") or {}).items():
                v = (r.get("metrics") or {}).get(metric)
                if isinstance(ci, list) and len(ci) == 2 and isinstance(v, int | float) and None not in ci:
                    rows.append({"label": f"{r.get('name')}: {metric}"[:44], "value": float(v), "lo": float(ci[0]),
                                 "hi": float(ci[1]), "slot": 1})
        if rows:
            any_ci = True
            out.append(f"<h3>{_esc(study)}</h3>" + interval_chart(rows[:40], "value (stored interval)"))
            if len(rows) > 40:
                out.append(f'<p class="note">{len(rows) - 40} more intervals in the registry files.</p>')
    if not any_ci:
        out.append('<p class="missing">No record stores an interval yet.</p>')
    return "".join(out)


def section_sprint(root: Path) -> str:
    p = root / "docs" / "autonomous_sprint_results.json"
    out = ['<h2 id="sprint">Sprint findings and verification</h2>']
    if not p.exists():
        return out[0] + '<p class="missing">docs/autonomous_sprint_results.json not found.</p>'
    s = json.loads(p.read_text())
    agents = s.get("agents", [])
    rows = []
    for a in agents:
        # Count severities as they stand after verification and correction (the final document's digest); fall
        # back to the specialist's own pre-verification report only where no digest exists, and say which.
        final = a.get("final") or {}
        found, source = (final.get("findings", []), "final") if final.get("available") else \
            (a.get("findings", []), "original report")
        sev = {}
        for f in found:
            s = str(f.get("severity", "?")).upper()
            sev[s] = sev.get(s, 0) + 1
        rows.append([a.get("id"), a.get("role"), a.get("doc"), sev.get("CRITICAL", 0), sev.get("HIGH", 0),
                     sev.get("MEDIUM", 0), sev.get("LOW", 0), source, a.get("verifier_recommendation"),
                     a.get("verified_confirmed"), a.get("verified_refuted"), a.get("merged")])
    out.append(table(["agent", "role", "document", "critical", "high", "medium", "low", "severities from",
                      "verifier", "confirmed", "refuted", "merged"], rows, numeric={3, 4, 5, 6, 9, 10}))
    return "".join(out)


def build(root: Path | None = None) -> str:
    root = Path(root or config.ROOT)
    records = tracking.load(registry=root / "experiments" / "registry")
    git = tracking.git_state(root)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    nav = " · ".join(f'<a href="#{i}">{t}</a>' for i, t in (
        ("baseline", "Baseline"), ("headline", "Headline uncertainty"), ("sensitivity", "Sensitivity"),
        ("benchmark", "Benchmark"), ("registry", "Registry"), ("studies", "By study"), ("sprint", "Sprint")))
    body = "".join([
        "<header><h1>Fraud detection: research dashboard</h1>",
        f'<div class="meta">Generated {now} from commit <code>{_esc((git.get("commit") or "")[:12])}</code>'
        f'{" (dirty tree)" if git.get("dirty") else ""}. {nav}</div></header>',
        f'<div class="banner"><b>Data.</b> {_esc(config.data_source())}. Benchmark rows are labelled by what each '
        "dataset is (synthetic, synthetic from real, real anonymized). Everything here is read from generated files; "
        "nothing is typed in by hand.</div>",
        section_baseline(root), section_headline(root), section_sensitivity(root), section_benchmark(root),
        section_registry(records), section_studies(records), section_sprint(root),
    ])
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width, initial-scale=1"><title>Research dashboard</title><style>{CSS}</style>'
            f'</head><body><div class="viz-root"><main>{body}</main></div></body></html>')


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", default=None, help="output path (default site/research.html)")
    a = p.parse_args(argv)
    out = Path(a.out) if a.out else Path(config.ROOT) / "site" / "research.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
