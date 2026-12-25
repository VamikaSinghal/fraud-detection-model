"""`make demo`, checked without a browser, in two ways:

1. Streamlit's own headless test runner (`streamlit.testing.v1.AppTest`) executes src/fraud_detection/dashboard.py
   once, as a browser session would, and reports any exception and the decision it shows.
2. `streamlit run src/fraud_detection/dashboard.py` (the Makefile's command) is started headless on a free port with
   usage statistics off, and its health endpoint is polled; this checks that the server itself comes up.

Usage (from the workspace root): $PY scripts/sprint/a20-portfolio/demo_smoke.py [--out demo_smoke.json]
"""

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

APP = "src/fraud_detection/dashboard.py"


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def apptest() -> dict:
    from streamlit.testing.v1 import AppTest

    t0 = time.time()
    # AppTest resolves a relative path against the file that calls it (this script), not the working directory
    app = AppTest.from_file(str(Path.cwd() / APP), default_timeout=180)
    app.run()
    out = {"seconds": round(time.time() - t0, 1), "exception": [str(e.value) for e in app.exception] or None}
    out["metrics"] = {m.label: m.value for m in app.metric}
    out["expanders"] = [e.label for e in app.expander]
    return out


def server(timeout: float = 90.0) -> dict:
    port = free_port()
    cmd = [sys.executable, "-m", "streamlit", "run", APP, "--server.headless", "true", "--server.port", str(port),
           "--browser.gatherUsageStats", "false"]
    log = open("demo_smoke.log", "w")
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    res = {"command": " ".join(cmd[2:]), "healthy": False}
    try:
        while time.time() - t0 < timeout and proc.poll() is None:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/_stcore/health", timeout=5) as r:  # noqa: S310
                    res["healthy"] = r.read().decode().strip() == "ok"
                    break
            except OSError:
                time.sleep(0.5)
        res["startup_seconds"] = round(time.time() - t0, 1)
    finally:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=20)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            os.killpg(proc.pid, signal.SIGKILL)
        log.close()
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    res = {"apptest": apptest(), "server": server()}
    ok = not res["apptest"]["exception"] and res["server"]["healthy"]
    res["ok"] = bool(ok)
    text = json.dumps(res, indent=2, default=str)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
