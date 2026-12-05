"""fraud-redteam: run the red-team study, write its report, or show one stored result.

  fraud-redteam run [--config redteam/configs/redteam.toml]
  fraud-redteam report [--name redteam-v2]
  fraud-redteam show --attack whitebox --system S2_deployed [--world recorded] [--name redteam-v2]
"""

import argparse
import json
import sqlite3

import pandas as pd

from fraud_detection.redteam import report, runner


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", default=str(runner.REPO / "redteam" / "configs" / "redteam.toml"))
    r.add_argument("--no-report", action="store_true")
    rep = sub.add_parser("report")
    rep.add_argument("--name", default="redteam-v2")
    rep.add_argument("--out", default=None)
    sh = sub.add_parser("show")
    sh.add_argument("--name", default="redteam-v2")
    sh.add_argument("--attack", required=True)
    sh.add_argument("--system", required=True)
    sh.add_argument("--world", default="recorded")
    a = p.parse_args(argv)
    if a.cmd == "run":
        cfg = runner.load_config(a.config)
        out = runner.run(cfg, a.config)
        if not a.no_report and cfg["run"]["name"] != "smoke":
            report.write(out)
    elif a.cmd == "report":
        path = report.write(runner.RESULTS / a.name, a.out)
        print(f"wrote {path}")
    else:
        con = sqlite3.connect(runner.RESULTS / a.name / "attacks.sqlite")
        q = "SELECT * FROM results WHERE attack = ? AND system = ? AND world = ?"
        df = pd.read_sql(q, con, params=(a.attack, a.system, a.world))
        con.close()
        print(json.dumps(df.to_dict("records"), indent=1))


if __name__ == "__main__":
    main()
