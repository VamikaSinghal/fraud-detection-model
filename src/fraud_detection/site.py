"""Build a self-contained HTML results site from the artifacts: one file, no server, no external requests.

`site/index.html` holds the executive summary, every report in the order REPORT.md uses, the generated documents
(model card, datasheet, threat model) and every figure, embedded as data URIs so the file can be emailed, attached
to a pull request, or opened offline. Nothing is computed here; like REPORT.md it is assembled from what the trust
modules wrote, and a report that has not been generated is listed as missing.
"""

import argparse
import base64
import html
import re
from datetime import date

from fraud_detection import config
from fraud_detection.report import ORDER, executive_summary

SITE_PATH = None  # output file; None means <config.ROOT>/site/index.html, looked up when main() runs
DOCS = [("model_card", "Model card", "MODEL_CARD.md"), ("datasheet", "Datasheet", "DATASHEET.md"),
        ("threat_model", "Threat model", "THREAT_MODEL.md")]
FIGURE_REF = re.compile(r"reports/figures/([A-Za-z0-9_.-]+\.png)")

CSS = """
:root { --bg: #ffffff; --fg: #1d1d1f; --muted: #5f6368; --line: #e3e3e6; --card: #f7f7f8; --accent: #2f6fdd; }
@media (prefers-color-scheme: dark) {
  :root { --bg: #141416; --fg: #ececef; --muted: #a0a0a8; --line: #2c2c31; --card: #1c1c20; --accent: #7aa7ff; }
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--fg); font: 15px/1.55 -apple-system, BlinkMacSystemFont,
       "Segoe UI", Roboto, sans-serif; }
.layout { display: grid; grid-template-columns: 240px minmax(0, 1fr); min-height: 100vh; }
nav { position: sticky; top: 0; align-self: start; height: 100vh; overflow-y: auto; padding: 20px 16px;
      border-right: 1px solid var(--line); background: var(--card); }
nav a { display: block; color: var(--muted); text-decoration: none; padding: 3px 6px; border-radius: 6px;
        font-size: 13px; }
nav a:hover { color: var(--fg); background: var(--line); }
nav h4 { margin: 18px 6px 6px; font-size: 11px; text-transform: uppercase; letter-spacing: .06em;
         color: var(--muted); }
main { padding: 32px 40px 80px; max-width: 1100px; }
header { border-bottom: 1px solid var(--line); margin-bottom: 24px; padding-bottom: 16px; }
header h1 { margin: 0 0 6px; font-size: 26px; }
.meta { color: var(--muted); font-size: 13px; }
section { margin: 36px 0; scroll-margin-top: 16px; }
section > h2 { font-size: 20px; border-bottom: 1px solid var(--line); padding-bottom: 6px; }
h3 { font-size: 16px; } h4 { font-size: 14px; }
.summary li { margin: 6px 0; }
.wrap { overflow-x: auto; }
table { border-collapse: collapse; margin: 12px 0; font-size: 13px; }
th, td { border: 1px solid var(--line); padding: 5px 9px; text-align: left; vertical-align: top; }
th { background: var(--card); }
code { background: var(--card); border: 1px solid var(--line); border-radius: 4px; padding: 0 4px; font-size: 12.5px; }
pre code { display: block; padding: 10px; overflow-x: auto; }
figure { margin: 16px 0; } figure img { max-width: 100%; border: 1px solid var(--line); border-radius: 8px;
                                         background: #fff; }
figcaption { color: var(--muted); font-size: 12px; }
.missing { color: var(--muted); font-style: italic; }
a { color: var(--accent); }
@media (max-width: 800px) { .layout { grid-template-columns: 1fr; } nav { position: static; height: auto; }
                            main { padding: 20px 16px 60px; } }
"""


def site_path():
    return SITE_PATH or config.under_root("site", "index.html")


def _renderer():
    try:
        import mistune

        return mistune.create_markdown(escape=True, plugins=["table", "strikethrough"])
    except ImportError:  # dev extra not installed: fall back to preformatted text
        return lambda text: f"<pre>{html.escape(text)}</pre>"


def _figure(name: str) -> str:
    path = config.FIGURES_DIR / name
    if not path.exists():
        return ""
    data = base64.b64encode(path.read_bytes()).decode()
    return (f'<figure><img alt="{html.escape(name)}" src="data:image/png;base64,{data}">'
            f"<figcaption>{html.escape(name)}</figcaption></figure>")


def _inline(render, line: str) -> str:
    """Render one markdown line without the paragraph wrapper."""
    out = render(line).strip()
    return out[3:-4] if out.startswith("<p>") and out.endswith("</p>") else out


def _strip_title(text: str) -> str:
    text = re.sub(r"^# .*\n", "", text, count=1)
    return re.sub(r"^(#+) ", r"#\1 ", text, flags=re.MULTILINE)  # demote one level: the section supplies the h2


def section(key: str, title: str, path, render) -> tuple[str, bool]:
    if not path.exists():
        return (f'<section id="{key}"><h2>{html.escape(title)}</h2><p class="missing">Not generated.</p></section>',
                False)
    text = path.read_text()
    figures = list(dict.fromkeys(FIGURE_REF.findall(text)))
    body = render(_strip_title(text))
    body = body.replace("<table>", '<div class="wrap"><table>').replace("</table>", "</table></div>")
    figs = "".join(_figure(f) for f in figures)
    return f'<section id="{key}"><h2>{html.escape(title)}</h2>{body}{figs}</section>', True


def build() -> str:
    render = _renderer()
    from fraud_detection.lineage import audit

    try:
        fp = audit()["model"]["fingerprint"]
    except Exception:  # noqa: BLE001 - a site without a model is still a site
        fp = None
    summary = "".join(f"<li>{_inline(render, line)}</li>" for line in executive_summary())
    report_secs, nav_reports, missing = [], [], []
    for name in ORDER:
        title = name.replace("_", " ").capitalize()
        sec, ok = section(name, title, config.under_root("reports", f"{name}.md"), render)
        report_secs.append(sec)
        nav_reports.append(f'<a href="#{name}">{html.escape(title)}</a>')
        if not ok:
            missing.append(name)
    doc_secs, nav_docs = [], []
    for key, title, fname in DOCS:
        sec, ok = section(key, title, config.under_root(fname), render)
        doc_secs.append(sec)
        nav_docs.append(f'<a href="#{key}">{html.escape(title)}</a>')
        if not ok:
            missing.append(fname)
    meta = (f"Generated {date.today().isoformat()} by <code>fraud-site</code> · data: "
            f"{html.escape(config.data_source())}" + (f" · model fingerprint <code>{fp}</code>" if fp else ""))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Fraud detection results</title><style>{CSS}</style></head>
<body><div class="layout">
<nav><h4>Overview</h4><a href="#summary">Executive summary</a>
<h4>Reports</h4>{''.join(nav_reports)}
<h4>Documents</h4>{''.join(nav_docs)}</nav>
<main><header><h1>Fraud detection: results</h1><div class="meta">{meta}</div></header>
<section id="summary"><h2>Executive summary</h2><ul class="summary">{summary}</ul>
{('<p class="missing">Not generated: ' + html.escape(', '.join(missing)) + '.</p>') if missing else ''}</section>
{''.join(report_secs)}
{''.join(doc_secs)}
</main></div></body></html>
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default=None, help="default: site/index.html under the repository root")
    a = p.parse_args()
    from pathlib import Path

    out = Path(a.out) if a.out else site_path()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build())
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
