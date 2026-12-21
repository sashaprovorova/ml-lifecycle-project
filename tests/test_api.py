from unittest.mock import Mock
import httpx
import pytest
from fastapi.testclient import TestClient
from app import main

@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(main, "APP_MODE", "demo")
    monkeypatch.setattr(main, "PROMPT_VERSION", "candidate_v3")
    monkeypatch.setattr(main, "OLLAMA_MODEL", "qwen2.5:3b")
    monkeypatch.setattr(main, "APP_VERSION", "0.1.0")

    with TestClient(main.app) as test_client:
        yield test_client


def test_health(client, monkeypatch):
    mock_response=Mock()
    mock_response.json.return_value={"models": [{"name": "qwen2.5:3b"}]}
    monkeypatch.setattr(main.httpx, "get", Mock(return_value=mock_response))
    response=client.get("/health")
    assert response.status_code==200
    assert response.json()["status"]=="ok"
    assert response.json()["mode"]=="demo"
    assert response.json()["release_status"]=="blocked"


def test_health_unavailable(client, monkeypatch):
    monkeypatch.setattr(main.httpx, "get", Mock(side_effect=httpx.ConnectError("Connection failed")))
    response=client.get("/health")
    assert response.status_code==503


def test_version(client):
    response = client.get("/version")

    assert response.status_code==200
    assert response.json()=={
        "app_version": "0.1.0",
        "model": "qwen2.5:3b",
        "prompt_version": "candidate_v3",
        "mode": "demo",
        "release_status": "blocked"
    }


def test_predict(client, monkeypatch):
    mock_classify = Mock(return_value=("small", { "prompt_tokens": 120, "completion_tokens": 4}))
    monkeypatch.setattr(main, "classify_review_with_metadata", mock_classify)
    review="The dress was too tight."
    response=client.post("/predict", json={"review_text": review})
    assert response.status_code==200

    data = response.json()
    assert data["prediction"]=="small"
    assert data["model"]=="qwen2.5:3b"
    assert data["prompt_version"]=="candidate_v3"
    assert data["app_version"]=="0.1.0"
    assert data["mode"]=="demo"
    assert data["release_status"]=="blocked"
    assert data["latency_seconds"]>=0
    assert data["request_id"]==response.headers["X-Request-ID"]

    mock_classify.assert_called_once_with(review, "candidate_v3", "qwen2.5:3b")


@pytest.mark.parametrize("payload", [
    {"review_text": ""},
    {"review_text": "   "},
    {},
    {"review_text": 123},
    {"review_text": "a" * 2001},
    {"review_text": None}
])
def test_invalid_input(client, monkeypatch, payload):
    mock_classify = Mock()
    monkeypatch.setattr(main,"classify_review_with_metadata", mock_classify)
    response = client.post("/predict", json=payload)
    assert response.status_code==422
    assert response.json()["request_id"]==response.headers["X-Request-ID"]
    mock_classify.assert_not_called()


@pytest.mark.parametrize("error, expected_status", [
    (httpx.ConnectError("Connection failed"), 503),
    (httpx.ReadTimeout("Inference timeout"), 504),
    (RuntimeError("Unexpected model output"), 502)
])
def test_model_errors(client, monkeypatch, error, expected_status):
    monkeypatch.setattr(main, "classify_review_with_metadata", Mock(side_effect=error))
    response = client.post("/predict", json={"review_text": "Example review"})
    assert response.status_code == expected_status


def test_production_blocked(client, monkeypatch):
    monkeypatch.setattr(main, "APP_MODE", "production")
    mock_classify=Mock()
    monkeypatch.setattr(main, "classify_review_with_metadata", mock_classify)
    response = client.post("/predict", json={"review_text": "Example review"})
    assert response.status_code==503
    mock_classify.assert_not_called()


def test_unique_request_ids(client):
    first=client.get("/version")
    second=client.get("/version")
    assert first.headers["X-Request-ID"]!=second.headers["X-Request-ID"]