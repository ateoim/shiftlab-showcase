"""FastAPI contract and anti-leakage tests for ShiftLab (minerisk/api.py)."""
from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from minerisk.api import create_app
from minerisk.replay import DEFAULT_OUT_DIR


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app(DEFAULT_OUT_DIR))


def test_health_and_openapi_docs(client):
    health = client.get("/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ready"
    assert body["row_count"] == 2584
    assert body["holdout_shifts"] == 776
    assert len(body["snapshot_id"]) == 12

    docs = client.get("/docs")
    assert docs.status_code == 200
    assert "SwaggerUIBundle" in docs.text

    schema = client.get("/openapi.json")
    assert schema.status_code == 200
    paths = schema.json()["paths"]
    assert {"/health", "/shifts/{shift_no}", "/shifts/{shift_no}/outcome", "/review"}.issubset(paths)


def test_shift_observation_never_serialises_future_outcomes(client):
    resp = client.get("/shifts/1808")
    assert resp.status_code == 200
    raw_text = resp.text
    assert "hazard_next_shift" not in raw_text
    assert "classification" not in raw_text

    body = resp.json()
    assert body["shift_no"] == 1808
    assert body["split"] == "holdout"
    assert body["risk_available"] is True
    assert body["explanation_available"] is True
    assert body["outcome_hidden"] is True
    assert all(pt["shift_no"] <= 1808 for pt in body["prior_history"])

    # Warm-up shift keeps null risk and no explanation.
    warm = client.get("/shifts/0")
    assert warm.status_code == 200
    warm_body = warm.json()
    assert warm_body["split"] == "warmup"
    assert warm_body["risk"] is None
    assert warm_body["risk_available"] is False
    assert warm_body["explanation"] is None


def test_shift_outcome_requires_explicit_route_and_unknown_id_returns_404(client):
    outcome = client.get("/shifts/2208/outcome")
    assert outcome.status_code == 200
    body = outcome.json()
    assert body["shift_no"] == 2208
    assert body["hazard_next_shift"] in (0, 1)
    assert body["classification"] in ("hit", "miss", "false_alarm", "correct_negative")

    missing_obs = client.get("/shifts/99999")
    assert missing_obs.status_code == 404
    missing_out = client.get("/shifts/99999/outcome")
    assert missing_out.status_code == 404


def test_review_success_and_error_recovery(client):
    # 1. Invalid negative budget -> 422
    bad_neg = client.post("/review", json={"split": "development", "budget": -5, "method": "model"})
    assert bad_neg.status_code == 422

    # 2. Excessive budget -> 422 with eligible_count
    bad_high = client.post("/review", json={"split": "holdout", "budget": 900, "method": "model"})
    assert bad_high.status_code == 422
    assert bad_high.json()["eligible_count"] == 776

    # 3. Corrected valid request -> 200 with verified development counts
    ok = client.post("/review", json={"split": "development", "budget": 50, "method": "model"})
    assert ok.status_code == 200
    data = ok.json()
    assert data["eligible_count"] == 1266
    assert data["excluded_count"] == 542
    assert data["hits"] == 9
    assert data["false_alarms"] == 41
    assert len(data["selected_shift_ids"]) == 50

    # 4. Zero budget -> 200 with empty selection and null precision
    zero = client.post("/review", json={"split": "holdout", "budget": 0, "method": "pulses"})
    assert zero.status_code == 200
    zero_data = zero.json()
    assert zero_data["selected_shift_ids"] == []
    assert zero_data["precision"] is None


@pytest.mark.parametrize(
    "payload",
    [
        {"split": "development", "budget": 50.0, "method": "model"},
        {"split": "development", "budget": True, "method": "model"},
        {"split": "development", "budget": "50", "method": "model"},
        {"split": "development", "budget": 50, "method": "model", "path": "/etc/passwd"},
        {"split": "test", "budget": 50, "method": "model"},
        {"split": "holdout", "budget": 50, "method": "other"},
    ],
)
def test_review_rejects_strict_type_and_extra_field_violations(client, payload):
    resp = client.post("/review", json=payload)
    assert resp.status_code == 422


def test_review_compare_endpoint_matches_domain(client):
    resp = client.post("/review/compare", json={"split": "holdout", "budget": 50})
    assert resp.status_code == 200
    body = resp.json()
    assert body["model"]["hits"] == 1
    assert body["pulses"]["hits"] == 4
    assert body["shared_count"] == 11
    assert body["causal_alert_reference"]["alerts"] == 92


def test_health_fails_loudly_when_file_deleted_and_recovers_on_restore(tmp_path: Path):
    snap_dir = tmp_path / "outputs"
    shutil.copytree(DEFAULT_OUT_DIR, snap_dir)
    disposable_client = TestClient(create_app(snap_dir))

    assert disposable_client.get("/health").status_code == 200

    shifts_file = snap_dir / "shifts.csv"
    backup = shifts_file.read_bytes()
    shifts_file.unlink()

    down = disposable_client.get("/health")
    assert down.status_code == 503
    assert down.json()["status"] == "unavailable"
    assert "shifts.csv" in down.json()["detail"]

    shifts_file.write_bytes(backup)
    up = disposable_client.get("/health")
    assert up.status_code == 200
    assert up.json()["status"] == "ready"
