import pytest
from conftest import ADMIN_KEY, reserve
from fastapi.testclient import TestClient

from parking_bot.api import create_app


@pytest.fixture
def client(assistant):
    with TestClient(create_app(assistant)) as test_client:
        yield test_client


def test_chat_endpoint_and_history(client):
    first = client.post("/chat", json={"message": "What are your opening hours?"}).json()
    assert first["stage"] == "info" and "Sunday" in first["replies"][0]
    second = client.post("/chat", json={"message": "Hello", "session_id": first["session_id"]}).json()
    assert second["session_id"] == first["session_id"]
    history = client.get(f"/chat/{first['session_id']}/messages").json()
    assert [m["role"] for m in history["messages"]] == ["user", "assistant", "user", "assistant"]
    assert client.post("/chat", json={"message": ""}).status_code == 422
    assert client.post("/chat", json={"message": "hi", "session_id": "../../x"}).status_code == 422


def test_admin_endpoints_require_api_key(client):
    assert client.get("/admin/requests").status_code == 401
    assert client.get("/admin/requests", headers={"X-API-Key": "wrong"}).status_code == 401
    assert client.get("/admin/requests", headers={"X-API-Key": ADMIN_KEY}).json() == []


def test_admin_api_disabled_without_configured_key(assistant):
    assistant.settings.admin_api_key = ""
    with TestClient(create_app(assistant)) as client:
        assert client.get("/admin/requests", headers={"X-API-Key": ""}).status_code == 503


def test_admin_decision_flow_over_rest(client, assistant):
    pending = reserve(assistant)
    headers = {"X-API-Key": ADMIN_KEY}
    listed = client.get("/admin/requests", params={"status": "pending"}, headers=headers).json()
    assert [r["request_id"] for r in listed] == [pending.request_id]
    url = f"/admin/requests/{pending.request_id}/decision"
    assert client.post(url, json={"comment": "hmm"}, headers=headers).status_code == 422
    decided = client.post(url, json={"decision": "approve", "admin": "alice"}, headers=headers)
    assert decided.status_code == 200
    body = decided.json()
    assert body["request"]["status"] == "approved" and body["request"]["decided_by"] == "alice"
    assert body["record"]["status"] == "recorded"
    assert client.post(url, json={"decision": "reject"}, headers=headers).status_code == 409
    assert client.get("/admin/requests/RSV-NOPE", headers=headers).status_code == 404
    messages = client.get(f"/chat/{pending.session_id}/messages").json()
    assert messages["stage"] == "info" and "approved" in messages["messages"][-1]["content"]


def test_health_and_ui(client):
    assert client.get("/health").json()["status"] == "ok"
    assert "ParkBot" in client.get("/").text
