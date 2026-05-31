"""
api tests — 最小統合テスト（FastAPI TestClient）

実行:
    python -m pytest tests/test_api.py -v
"""
from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient


@pytest.fixture(scope="module")
def client():
    os.environ.pop("PORTAL_API_KEYS", None)
    from api.main import app
    return TestClient(app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"
    assert r.headers.get("X-Request-ID")


def test_ready(client):
    r = client.get("/ready")
    assert r.status_code == 200
    body = r.json()
    assert "vectorstore_ready" in body


def test_search_query_validation(client):
    r = client.post("/api/search/query", json={"question": "  ", "mode": "inquiry"})
    assert r.status_code == 400


def test_docgen_invalid_mode(client):
    r = client.post(
        "/api/docgen/generate",
        json={"text": "テスト文書", "mode": "unknown_mode"},
    )
    assert r.status_code == 400


def test_request_id_propagation(client):
    r = client.get("/health", headers={"X-Request-ID": "abc-123"})
    assert r.headers.get("X-Request-ID") == "abc-123"


def test_api_key_required_when_set(monkeypatch):
    monkeypatch.setenv("PORTAL_API_KEYS", "secret1,secret2")
    from api.main import app
    c = TestClient(app)
    r = c.post("/api/docgen/generate", json={"text": "x", "mode": "要約"})
    assert r.status_code == 401
    r = c.post(
        "/api/docgen/generate",
        json={"text": "x", "mode": "要約"},
        headers={"X-API-Key": "wrong"},
    )
    assert r.status_code == 401
