"""HTTP contract: generation, artifacts, mutation audit, evaluation and errors."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from pid_factory.api.app import create_app
from pid_factory.core.config import Settings

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def client(tmp_path) -> TestClient:
    settings = Settings(
        artifact_root=tmp_path / "outputs",
        static_dir=REPO_ROOT / "static",
        app_env="test",
        offline_latency_ms=1,
        log_json=False,
        log_level="WARNING",
    )
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


def test_end_to_end_api(client: TestClient) -> None:
    index = client.get("/")
    assert index.status_code == 200
    assert "Visual Task Factory" in index.text

    health = client.get("/healthz")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert health.headers["X-Content-Type-Options"] == "nosniff"
    assert "default-src 'self'" in health.headers["Content-Security-Policy"]

    ready = client.get("/readyz")
    assert ready.status_code == 200
    assert ready.json()["status"] == "ready"

    providers = client.get("/api/providers").json()["providers"]
    offline = next(item for item in providers if item["provider"] == "offline")
    assert offline["available"] is True
    assert offline["requires_key"] is False
    for provider in providers:
        if provider["provider"] != "offline":
            assert provider["available"] is False

    generated = client.post(
        "/api/generate",
        json={
            "worlds": 1,
            "difficulty": "clean",
            "seed": 1234,
            "task_types": [
                "flow_reachability",
                "fault_isolation",
                "conditional_counting",
                "compliance_check",
            ],
        },
    )
    assert generated.status_code == 201, generated.text
    payload = generated.json()
    assert payload["task_count"] >= 4
    assert payload["world_count"] == 1
    assert payload["seed"] == 1234
    task_ids = [task["task_id"] for task in payload["tasks"]]
    assert len(set(task_ids)) >= 4

    listing = client.get("/api/tasks", params={"limit": 10}).json()
    assert listing["total"] >= 4
    assert {item["task_id"] for item in listing["items"]} == set(task_ids)
    first = listing["items"][0]
    assert first["image_url"].startswith("/artifacts/images/")

    filtered = client.get("/api/tasks", params={"task_type": "fault_isolation"}).json()
    assert filtered["total"] == 1
    filtered_tier = client.get("/api/tasks", params={"difficulty": "degraded_scan"}).json()
    assert filtered_tier["total"] == 0

    detail = client.get(f"/api/tasks/{task_ids[0]}").json()
    assert detail["task_id"] == task_ids[0]
    assert detail["ground_truth"]["display"]
    assert len(detail["world"]["nodes"]) >= 18

    image = client.get(detail["image_url"])
    assert image.status_code == 200
    assert image.headers["content-type"] == "image/png"
    assert image.content.startswith(b"\x89PNG\r\n\x1a\n")

    worlds = client.get("/api/worlds").json()
    assert worlds["total"] == 1
    world_detail = client.get(f"/api/worlds/{detail['world']['world_id']}")
    assert world_detail.status_code == 200

    validation = client.post("/api/validate", json={"task_id": task_ids[0]})
    assert validation.status_code == 200, validation.text
    report = validation.json()
    assert report["verdict"] == "pass"
    assert report["mutation"]["sha256_before"] != report["mutation"]["sha256_after"]
    assert report["mutation"]["stale_answer_still_valid"] is False
    mutated_image = client.get(report["mutation"]["mutated_image_url"])
    assert mutated_image.status_code == 200
    assert mutated_image.content.startswith(b"\x89PNG\r\n\x1a\n")

    validations = client.get("/api/validations").json()
    assert validations["total"] == 1
    fetched = client.get(f"/api/validations/{task_ids[0]}")
    assert fetched.status_code == 200
    assert fetched.json()["verdict"] == "pass"

    for mode in ("blind", "vision"):
        evaluation = client.post(
            "/api/evaluate",
            json={"task_ids": task_ids, "provider": "offline", "mode": mode},
        )
        assert evaluation.status_code == 200, evaluation.text
        body = evaluation.json()
        assert body["mode"] == mode
        assert body["summary"]["evaluated"] >= 4
        assert body["results"][0]["simulated"] is True
        assert any("illustrative" in warning for warning in body["warnings"])
        assert all(
            result["ground_truth_display"]
            and result["status"] in ("ok", "error")
            for result in body["results"]
        )

    results = client.get("/api/results", params={"limit": 100}).json()
    assert results["total"] >= 8
    assert results["summary"]["evaluated"] >= 8
    assert {group["key"] for group in results["summary"]["by_mode"]} == {"blind", "vision"}
    blind_only = client.get("/api/results", params={"mode": "blind"}).json()
    assert blind_only["total"] >= 4

    batches = client.get("/api/evaluations").json()
    assert batches["total"] == 2
    assert all(batch["evaluation_batch_id"] for batch in batches["items"])


def test_error_envelope_and_request_ids(client: TestClient) -> None:
    missing = client.get("/api/tasks/task_does_not_exist", headers={"X-Request-ID": "req_test_123"})
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "not_found"
    assert missing.json()["error"]["request_id"] == "req_test_123"
    assert missing.headers["X-Request-ID"] == "req_test_123"

    invalid = client.post("/api/validate", json={})
    assert invalid.status_code == 422
    assert invalid.json()["error"]["code"] == "validation_error"

    oversized = client.post("/api/generate", json={"worlds": 21, "difficulty": "clean", "seed": 1})
    assert oversized.status_code == 422
    assert oversized.json()["error"]["code"] == "invalid_request"

    no_key = client.post(
        "/api/evaluate",
        json={"task_ids": ["task_missing"], "provider": "gemini", "mode": "vision"},
    )
    assert no_key.status_code == 400
    assert no_key.json()["error"]["code"] == "provider_configuration_error"

    missing_validation = client.get("/api/validations/task_none")
    assert missing_validation.status_code == 404

    unknown_route = client.get("/api/nope")
    assert unknown_route.status_code == 404
    assert "error" in unknown_route.json()


def test_provider_key_header_is_never_echoed(client: TestClient) -> None:
    generated = client.post(
        "/api/generate",
        json={"worlds": 1, "difficulty": "clean", "seed": 9, "task_types": ["flow_reachability"]},
    )
    task_ids = [task["task_id"] for task in generated.json()["tasks"]]
    secret = "sk-super-secret-value-that-must-not-leak"
    response = client.post(
        "/api/evaluate",
        json={"task_ids": task_ids[:1], "provider": "offline", "mode": "blind"},
        headers={"X-Provider-Api-Key": secret},
    )
    assert response.status_code == 200
    assert secret not in response.text
    assert secret not in str(response.headers)
