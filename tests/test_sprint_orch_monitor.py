"""Orchestrator follow-up from the A07 correction (docs/observability_gap_study.md, OBS-12): /monitor reads the
monitoring reference from monitor.reference_path(), so a workspace that moves config.MODELS_DIR is not served the
repository's own reference."""
import json

from fastapi.testclient import TestClient

from fraud_detection import api, config, monitor


def test_monitor_endpoint_follows_a_moved_models_directory(tmp_path, monkeypatch):
    # the import-time reference exists, as it does in a trained checkout; the moved models directory has none
    shipped = tmp_path / "repo_models" / "monitor_reference.json"
    shipped.parent.mkdir()
    shipped.write_text(json.dumps({"features": {}}))
    monkeypatch.setattr(monitor, "REFERENCE_PATH", shipped)
    monkeypatch.setattr(monitor, "_IMPORT_TIME_REFERENCE_PATH", shipped)
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "moved_models")
    monkeypatch.setattr(config, "ROOT", tmp_path)
    for var in ("FRAUD_API_KEY", "FRAUD_REQUIRE_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    r = TestClient(api.app).get("/monitor")
    assert r.status_code == 503, r.text
    assert "no monitoring reference" in r.json()["detail"]
