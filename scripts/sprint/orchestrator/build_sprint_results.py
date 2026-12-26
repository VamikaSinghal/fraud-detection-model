"""Assemble docs/autonomous_sprint_results.json: the machine-readable summary of the autonomous sprint.

Inputs, all generated or hand-reviewed, nothing invented here:
- experiments/results/orchestrator/agent_reports/<slug>.report.json   each specialist's structured report
- experiments/results/orchestrator/agent_reports/<slug>.verdict.json  the independent verifier's verdict on it
- experiments/results/orchestrator/agent_reports/<slug>.fix.json      the correction agent's report (fixes applied
                                                                      after the verdict, statements changed)
- experiments/results/orchestrator/digests/<slug>.json                a structured digest of the final, corrected
                                                                      document (findings as they stand after
                                                                      verification and correction)
- scripts/sprint/orchestrator/sprint_summary_input.json               orchestrator-authored: own findings, integration
                                                                      fixes, cross-agent conclusions, next tasks
- git (which specialist branches are merged, local commits since the sprint's base commit)
- experiments/registry (provenance records per study)

A digest describes its document as it stood when the digest was written. Where a later merge fixed or partly fixed a
finding the digest still reports open, the input's `fixed_since` map, {slug: {finding id: {"status": "fixed" or
"partly fixed", "commit": ..., "by": ..., "note": ...}}}, is copied onto that finding in "final" as its `fixed_since`
entry; the digest's own fields (severity, claim) are left as written. An entry that names no agent or no finding of
that agent's digest stops the build.

The digest's open_issues, bugs, cross_links and next_tasks describe that time too. The input's `superseded` map,
{slug: {field: {index: {"quote": ..., "status": ..., "commit": ..., "by": ..., "note": ...}}}}, records the entries a
later commit fixed, did or made out of date; index counts from 0 and is written as a string ("0", "1", ...), and quote
is a phrase of that entry, so a mark cannot land on another entry unnoticed. Each mark goes next to its entry in
"final": a dict entry (bugs, cross_links) gets a `superseded` key, and a string entry (open_issues, next_tasks) becomes
{"text": <the entry as written>, "superseded": ...}. The entry's text is unchanged. A mark that names no agent, another
field, an entry the digest does not have, a status outside SUPERSEDED_STATUS or a quote the entry does not contain
stops the build. The tests are in test_build_sprint_results.py next to this file.

Run from the repository root:  python scripts/sprint/orchestrator/build_sprint_results.py [--tests "<pytest summary>"]
(standard library and git only; it also runs on Python 3.9, such as the system python3 on macOS)
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

UTC = timezone.utc  # noqa: UP017 (datetime.UTC needs Python 3.11; the builder also runs on the system python3)

ROOT = Path(__file__).resolve().parents[3]
REPORTS = ROOT / "experiments" / "results" / "orchestrator" / "agent_reports"
DIGESTS = ROOT / "experiments" / "results" / "orchestrator" / "digests"
INPUT = Path(__file__).with_name("sprint_summary_input.json")
OUT = ROOT / "docs" / "autonomous_sprint_results.json"
BASE = "4e2fb2f8d446633edb37db8cbe8c1dee7aa218f7"

AGENTS = [
    ("A01", "a01-methodology", "Scientific methodology auditor", "docs/deep_methodology_audit.md"),
    ("A02", "a02-data-realism", "Data scientist: data realism", "docs/data_realism_audit.md"),
    ("A03", "a03-statistics", "Statistical scientist", "docs/statistical_reliability_audit.md"),
    ("A04", "a04-redteam", "Adversarial ML red team", "docs/adaptive_red_team_report.md"),
    ("A05", "a05-defenses", "Defense researcher", "docs/defense_effectiveness_audit.md"),
    ("A06", "a06-operations", "Fraud operations researcher", "docs/operational_realism_audit.md"),
    ("A07", "a07-observability", "Drift and observability researcher", "docs/observability_gap_study.md"),
    ("A08", "a08-privacy", "Privacy researcher", "docs/privacy_deep_audit.md"),
    ("A09", "a09-fairness", "Fairness researcher", "docs/fairness_deep_audit.md"),
    ("A10", "a10-llm-safety", "LLM safety researcher", "docs/llm_safety_red_team.md"),
    ("A11", "a11-architecture", "Software architect", "docs/architecture_review.md"),
    ("A12", "a12-testing", "Testing engineer", "docs/test_suite_audit.md"),
    ("A13", "a13-security", "Security engineer", "docs/security_audit.md"),
    ("A14", "a14-performance", "Performance engineer", "docs/performance_audit.md"),
    ("A15", "a15-reproducibility", "Reproducibility engineer", "docs/reproducibility_audit.md"),
    ("A16", "a16-datasets", "Dataset researcher", "docs/dataset_research.md"),
    ("A17", "a17-novelty", "Research novelty analyst", "docs/research_novelty_audit.md"),
    ("A18", "a18-baselines", "ML baseline researcher", "docs/baseline_comparison.md"),
    ("A19", "a19-calibration", "Model calibration researcher", "docs/calibration_research.md"),
    ("A20", "a20-portfolio", "Portfolio and product engineer", "docs/project_positioning.md"),
]

SUPERSEDABLE = ("open_issues", "bugs", "cross_links", "next_tasks")
SUPERSEDED_STATUS = ("fixed", "partly fixed", "done", "partly done", "out of date", "partly out of date")
SUPERSEDED_KEYS = ("quote", "status", "commit", "by", "note")


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def merged(branch: str) -> bool | None:
    if not git("rev-parse", "--verify", "--quiet", branch):
        return None
    return subprocess.run(["git", "merge-base", "--is-ancestor", branch, "HEAD"], cwd=ROOT).returncode == 0


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def with_fixed_since(findings: list[dict], fixed: dict, slug: str) -> list[dict]:
    """The digest's findings, each fix made after the digest (the input's `fixed_since` entries for this agent)
    attached to the finding it names."""
    unknown = sorted(set(fixed) - {f["id"] for f in findings})
    if unknown:
        raise SystemExit(f"fixed_since names findings that {slug}'s digest does not have: {', '.join(unknown)}")
    return [{**f, "fixed_since": fixed[f["id"]]} if f["id"] in fixed else f for f in findings]


def entry_text(entry) -> str:
    """The text a superseded mark's quote must occur in: a string entry, or a dict entry's values joined by ' | '."""
    return entry if isinstance(entry, str) else " | ".join(str(v) for v in entry.values())


def with_superseded(entries: list, marks: dict, slug: str, field: str) -> list:
    """One field of the digest (open_issues, bugs, cross_links or next_tasks), each later change the input's
    `superseded` map records for an entry attached next to that entry; the entries' text is kept as written."""
    out = list(entries)
    for key, mark in marks.items():
        where = f"superseded {slug} {field}[{key}]"
        if not (isinstance(key, str) and key.isdigit() and key == str(int(key))) or int(key) >= len(entries):
            raise SystemExit(f"{where}: {slug}'s digest has {len(entries)} {field} entries, numbered from 0")
        if sorted(mark) != sorted(SUPERSEDED_KEYS) or not all(isinstance(mark[k], str) and mark[k] for k in mark):
            raise SystemExit(f"{where}: a mark needs exactly {', '.join(SUPERSEDED_KEYS)}, each a non-empty string")
        if mark["status"] not in SUPERSEDED_STATUS:
            raise SystemExit(f"{where}: status {mark['status']!r} is not one of {', '.join(SUPERSEDED_STATUS)}")
        entry = entries[int(key)]
        if mark["quote"] not in entry_text(entry):
            raise SystemExit(f"{where}: the entry does not contain the quote {mark['quote']!r}")
        note = {k: mark[k] for k in SUPERSEDED_KEYS if k != "quote"}
        if isinstance(entry, dict):
            out[int(key)] = {**entry, "superseded": note}
        else:
            out[int(key)] = {"text": entry, "superseded": note}
    return out


def agent_entry(aid: str, slug: str, role: str, doc: str, fixed_since: dict | None = None,
                superseded: dict | None = None) -> dict:
    report = load(REPORTS / f"{slug}.report.json")
    verdict = load(REPORTS / f"{slug}.verdict.json")
    fix = load(REPORTS / f"{slug}.fix.json")
    digest = load(DIGESTS / f"{slug}.json") or {}
    superseded = superseded or {}
    unknown = sorted(set(superseded) - set(SUPERSEDABLE))
    if unknown:
        raise SystemExit(f"superseded names fields of {slug} other than {', '.join(SUPERSEDABLE)}: "
                         f"{', '.join(unknown)}")
    marked = {field: with_superseded(digest.get(field, []), superseded.get(field, {}), slug, field)
              for field in SUPERSEDABLE}
    candidates = tuple(f"sprint/{slug}{suffix}" for suffix in ("-r4", "-r3", "-r2", "-resume", ""))
    branch = next((b for b in candidates if git("rev-parse", "--verify", "--quiet", b)), None)
    fix_branch = f"sprint/{slug}-fix" if git("rev-parse", "--verify", "--quiet", f"sprint/{slug}-fix") else None
    by_id = {f["id"]: f for f in (verdict or {}).get("findings", [])}
    findings = []
    for d in (report or {}).get("discoveries", []):
        v = by_id.get(d["id"])
        findings.append({"id": d["id"], "title": d["title"], "severity": d["severity"], "status": d["status"],
                         "new": d.get("new"), "evidence": d.get("evidence"), "reproduction": d.get("reproduction"),
                         "verifier_verdict": v["verdict"] if v else None,
                         "verifier_evidence": v["evidence"] if v else None})
    verdicts = Counter(f["verdict"] for f in (verdict or {}).get("findings", []))
    doc_exists = (ROOT / doc).exists()
    return {
        "id": aid, "slug": slug, "role": role, "doc": doc, "doc_exists": doc_exists,
        # A specialist that committed its document but stopped before returning its structured report (A12 and A20
        # hit a usage limit) still completed the work: its document was verified, corrected and digested.
        "completed": doc_exists and (report is not None or bool(digest)),
        "structured_report": report is not None,
        "branch": branch, "merged": merged(branch) if branch else None,
        # The final state: what the document says after independent verification and correction.
        "final": {
            "available": bool(digest),
            "summary": digest.get("summary"),
            "verification": digest.get("verification"),
            "findings": with_fixed_since(digest.get("findings", []), fixed_since or {}, slug),
            "claims_invalidated": digest.get("invalidated", []),
            "claims_survived": digest.get("survived", []),
            "bugs": marked["bugs"],
            "experiments": digest.get("experiments", []),
            "open_issues": marked["open_issues"],
            "wording_rules": digest.get("wording", []),
            "next_tasks": marked["next_tasks"],
            "cross_links": marked["cross_links"],
        },
        # The specialist's own report, before verification. Superseded by "final" wherever they differ.
        "original_report_note": "the specialist's report before independent verification; where it differs from "
                                "'final', the verifier and the correction pass changed it",
        "tests_status": (report or {}).get("tests_status"),
        "findings": findings,
        "claims_invalidated": (report or {}).get("claims_invalidated", []),
        "claims_survived": (report or {}).get("claims_survived", []),
        "bugs_fixed": (report or {}).get("bugs_fixed", []),
        "experiments": (report or {}).get("experiments", []),
        "remaining_uncertainties": (report or {}).get("remaining_uncertainties", []),
        "verified": verdict is not None,
        "verifier_recommendation": (verdict or {}).get("merge_recommendation"),
        "verifier_tests_pass": (verdict or {}).get("tests_pass"),
        "verifier_ownership_violations": (verdict or {}).get("ownership_violations", []),
        "verifier_overstatements": (verdict or {}).get("overstatements", []),
        "verifier_required_fixes": (verdict or {}).get("required_fixes", []),
        "verifier_summary": (verdict or {}).get("summary"),
        "verified_confirmed": verdicts.get("confirmed", 0) + verdicts.get("partially_confirmed", 0),
        "verified_refuted": verdicts.get("refuted", 0),
        "verified_not_reproducible": verdicts.get("not_reproducible", 0),
        "corrected": fix is not None, "fix_branch": fix_branch, "fix_tests_status": (fix or {}).get("tests_status"),
        "fix_merged": merged(fix_branch) if fix_branch else None,
        "corrections_applied": (fix or {}).get("fixes_applied", []),
        "corrections_not_applied": (fix or {}).get("fixes_not_applied", []),
        "statements_changed": (fix or {}).get("statements_changed", []),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--tests", default=None, help="final pytest summary line")
    p.add_argument("--lint", default=None, help="final ruff summary line")
    a = p.parse_args()
    orch = load(INPUT) or {}
    fixed = orch.get("fixed_since", {})
    unknown = sorted(set(fixed) - {slug for _, slug, _, _ in AGENTS})
    if unknown:
        raise SystemExit(f"fixed_since names agents that do not exist: {', '.join(unknown)}")
    marks = orch.get("superseded", {})
    unknown = sorted(set(marks) - {slug for _, slug, _, _ in AGENTS})
    if unknown:
        raise SystemExit(f"superseded names agents that do not exist: {', '.join(unknown)}")
    agents = [agent_entry(*x, fixed_since=fixed.get(x[1]), superseded=marks.get(x[1])) for x in AGENTS]
    all_findings = [f for ag in agents for f in ag["findings"]]
    severity = Counter(f["severity"] for f in all_findings if f["new"])
    final_findings = [f for ag in agents for f in ag["final"]["findings"]]
    verdicts = [f["verifier_verdict"] for f in all_findings]
    registry = Counter(pth.parent.name for pth in (ROOT / "experiments" / "registry").glob("*/*.json"))
    commits = git("log", "--format=%h %s", f"{BASE}..HEAD").splitlines()
    out = {
        "generated": datetime.now(UTC).isoformat(timespec="seconds"),
        "data": "synthetic PaySim-shaped data unless a finding says otherwise",
        "sprint": {"base_commit": BASE, "head_commit": git("rev-parse", "HEAD"),
                   "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                   "push_plan": "pushed to GitHub as its own branch once the sprint is finished; merging into "
                                "main waits for the owner's approval",
                   "baseline_snapshot": "experiments/baseline/2026-11-28-4e2fb2f/snapshot.json"},
        "totals": {
            "agents_planned": len(agents), "agents_completed": sum(ag["completed"] for ag in agents),
            "agents_with_structured_report": sum(ag["structured_report"] for ag in agents),
            "agents_verified": sum(ag["verified"] for ag in agents),
            "agents_merged": sum(bool(ag["merged"]) for ag in agents),
            "agents_corrected": sum(ag["corrected"] for ag in agents),
            "corrections_applied": sum(len(ag["corrections_applied"]) for ag in agents),
            "corrections_not_applied": sum(len(ag["corrections_not_applied"]) for ag in agents),
            "agents_with_final_digest": sum(ag["final"]["available"] for ag in agents),
            "final_findings_total": len(final_findings),
            "final_findings_by_severity": dict(Counter(f.get("severity") for f in final_findings)),
            "final_new_findings_by_severity": dict(Counter(f.get("severity") for f in final_findings
                                                           if f.get("new"))),
            "final_findings_by_verification": dict(Counter(f.get("verification") for f in final_findings)),
            "final_findings_fixed_since_digest": dict(Counter(f["fixed_since"]["status"] for f in final_findings
                                                              if "fixed_since" in f)),
            "final_entries_superseded_since_digest": {
                field: dict(Counter(e["superseded"]["status"] for ag in agents for e in ag["final"][field]
                                    if isinstance(e, dict) and "superseded" in e)) for field in SUPERSEDABLE},
            "new_findings_by_severity": dict(severity),
            "findings_total": len(all_findings),
            "findings_checked_by_verifier": sum(v not in (None, "not_checked") for v in verdicts),
            "findings_confirmed": sum(v in ("confirmed", "partially_confirmed") for v in verdicts),
            "findings_refuted": sum(v == "refuted" for v in verdicts),
            "bugs_fixed_by_agents": sum(len(ag["bugs_fixed"]) for ag in agents),
            "claims_invalidated": sum(len(ag["claims_invalidated"]) for ag in agents),
            "registry_records_by_study": dict(registry), "local_commits": len(commits),
        },
        "tests": {"final": a.tests, "lint": a.lint, "baseline": "100 passed, 6 xfailed"},
        "orchestrator": orch,
        "agents": agents,
        "local_commits": commits,
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    t = out["totals"]
    print(f"wrote {OUT.relative_to(ROOT)}: {t['agents_completed']}/{t['agents_planned']} completed "
          f"({t['agents_with_structured_report']} with a structured report), "
          f"{t['agents_verified']} verified, {t['agents_merged']} merged, {t['findings_total']} findings "
          f"({t['findings_confirmed']} confirmed, {t['findings_refuted']} refuted by verifiers); "
          f"{t['agents_with_final_digest']} final digests, {t['final_findings_total']} final findings")


if __name__ == "__main__":
    main()
