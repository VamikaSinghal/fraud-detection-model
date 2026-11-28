"""Scan the working tree and the full git history for credentials, printing only redacted matches.

Run from the worktree root:
    $PY scripts/sprint/a13-security/secret_scan.py [--out experiments/results/a13-security/secret_scan.json]

History: every added line of `git log -p --all` (all branches, including the other sprint branches). Working tree:
every file `git ls-files` knows plus untracked files that are not ignored, and, separately, the ignored-but-present
paths that most often hold credentials (.env*, kaggle.json, *.pem, *.key). A match is reported as pattern, location
and a redacted value (first four characters and the length); the value itself is never printed or stored.
Patterns are the usual high-signal ones; a generic "password/secret/token = <literal>" rule catches the rest and
is noisy by design, so its hits are listed for manual review rather than counted as leaks.
"""

import argparse
import json
import re
import subprocess
from pathlib import Path

HIGH = {
    "anthropic_key": r"sk-ant-[A-Za-z0-9_\-]{20,}",
    "openai_key": r"\bsk-(?:proj-)?[A-Za-z0-9]{32,}",
    "aws_access_key_id": r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b",
    "github_token": r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{40,})",
    "slack_token": r"\bxox[abprs]-[A-Za-z0-9-]{10,}",
    "google_api_key": r"\bAIza[0-9A-Za-z_\-]{35}\b",
    "private_key_block": r"-----BEGIN (?:RSA |EC |DSA |OPENSSH |PGP )?PRIVATE KEY-----",
    "jwt": r"\beyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}",
    "huggingface_token": r"\bhf_[A-Za-z0-9]{30,}\b",
    "stripe_live_key": r"\b[sr]k_live_[A-Za-z0-9]{20,}",
    "kaggle_json_key": r"\"key\"\s*:\s*\"[0-9a-f]{32}\"",
    "kaggle_env": r"KAGGLE_KEY\s*[=:]\s*['\"]?[0-9a-f]{32}",
    "supabase_token": r"\bsbp_[A-Za-z0-9]{30,}",
}
GENERIC = r"(?i)\b(password|passwd|secret|token|api[_-]?key)\b\s*[=:]\s*['\"]([^'\"\s]{8,})['\"]"


def redact(value: str) -> str:
    return f"{value[:4]}... ({len(value)} chars)"


def scan_text(text: str, where: str, hits: list, generic: list):
    for lineno, line in enumerate(text.splitlines(), 1):
        for name, pat in HIGH.items():
            for m in re.finditer(pat, line):
                hits.append({"pattern": name, "where": where, "line": lineno, "value": redact(m.group(0))})
        for m in re.finditer(GENERIC, line):
            context = line.strip()[:60].replace(m.group(2), "<redacted>")
            generic.append({"pattern": "generic_" + m.group(1).lower(), "where": where, "line": lineno,
                            "value": redact(m.group(2)), "context": context})


def git(*args) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True, errors="replace", check=True).stdout


def scan_history(hits, generic) -> dict:
    log = git("log", "-p", "--all", "--no-color", "--format=commit %H")
    commit, path, added, n_commits = None, None, [], 0

    def flush():
        if added:
            scan_text("\n".join(added), f"{commit[:10]}:{path}", hits, generic)
        added.clear()

    for line in log.splitlines():
        if line.startswith("commit ") and len(line) == 47:
            flush(); commit = line.split()[1]; n_commits += 1
        elif line.startswith("+++ "):
            flush(); path = line[6:] if line.startswith("+++ b/") else line[4:]
        elif line.startswith("+") and not line.startswith("+++"):
            added.append(line[1:])
    flush()
    return {"commits_scanned": n_commits, "history_bytes": len(log)}


def scan_tree(hits, generic) -> dict:
    files = [f for f in git("ls-files", "--cached", "--others", "--exclude-standard").splitlines() if f]
    n = 0
    for f in files:
        p = Path(f)
        if not p.is_file() or p.stat().st_size > 5_000_000:
            continue
        try:
            text = p.read_text(errors="replace")
        except OSError:
            continue
        n += 1
        scan_text(text, f, hits, generic)
    risky = [str(p) for pat in (".env", ".env.*", "**/kaggle.json", "**/*.pem", "**/*.key", "**/.netrc")
             for p in Path(".").glob(pat) if ".venv" not in p.parts and p.is_file()]
    return {"files_scanned": n, "credential_named_files_present": sorted(set(risky))}


def gitignore_coverage() -> dict:
    out = {}
    for probe in (".env", ".env.local", ".env.production", "kaggle.json", "sub/kaggle.json", "secrets.pem",
                  "id_rsa", "credentials.json", ".netrc", "runs/requests.jsonl", "models/best.joblib", ".claude/x"):
        r = subprocess.run(["git", "check-ignore", "-q", "--no-index", probe], capture_output=True)
        out[probe] = r.returncode == 0
    return out


def self_test() -> dict:
    """Plant six fake credentials (built at run time, never stored) and check the patterns find every one."""
    planted = {
        "anthropic_key": "ANTHROPIC_API_KEY=sk-ant-" + "a1" * 20,
        "aws_access_key_id": "aws = 'AKIA" + "ABCDEFGHIJKLMNOP" + "'",
        "github_token": "gh = 'ghp_" + "x" * 36 + "'",
        "kaggle_json_key": '{"username": "u", "key": "' + "0123456789abcdef" * 2 + '"}',
        "generic_password": "password = '" + "hunter2" * 2 + "'",
        "private_key_block": "-----BEGIN OPENSSH " + "PRIVATE KEY-----",
    }
    found = {}
    for name, line in planted.items():
        hits, generic = [], []
        scan_text(line, "self-test", hits, generic)
        found[name] = name in {h["pattern"] for h in hits + generic}
    return {"planted": len(planted), "detected": sum(found.values()), "by_pattern": found}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="experiments/results/a13-security/secret_scan.json")
    a = p.parse_args()
    hits, generic = [], []
    hist = scan_history(hits, generic)
    tree = scan_tree(hits, generic)
    res = {"self_test": self_test(), "history": hist, "tree": tree, "high_signal_hits": hits,
           "generic_hits_for_review": generic, "gitignore_covers": gitignore_coverage()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2))
    print(json.dumps({"self_test": res["self_test"], "history": hist, "tree": tree, "high_signal_hits": len(hits),
                      "high_signal_by_pattern": {k: sum(h["pattern"] == k for h in hits) for k in HIGH},
                      "generic_hits": len(generic), "gitignore_covers": res["gitignore_covers"]}, indent=1))
    for h in hits[:20]:
        print("HIGH", h)
    for g in generic[:40]:
        print("GENERIC", g)


if __name__ == "__main__":
    main()
