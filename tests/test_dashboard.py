from pathlib import Path

from streamlit.testing.v1 import AppTest

import fraud_detection

DASHBOARD = Path(fraud_detection.__file__).parent / "dashboard.py"


def test_dashboard_runs_headless(trained_workspace):
    app = AppTest.from_file(str(DASHBOARD), default_timeout=120)
    app.run()
    assert not app.exception, app.exception
    labels = {m.label: m.value for m in app.metric}
    assert labels["decision"] in ("FRAUD", "REVIEW", "LEGIT")
    titles = " ".join(e.label for e in app.expander)
    assert "Red-team" in titles and ("Recourse" in titles or labels["decision"] == "LEGIT")
