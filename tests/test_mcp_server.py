import socket
import threading
import time

import anyio
import pytest
import uvicorn
from mcp import Client
from starlette.testclient import TestClient

from parking_bot.mcp_server.client import LocalFileRecorder, McpRecorder, RecorderError, RecorderValidationError
from parking_bot.mcp_server.server import build_mcp_server, create_http_app
from parking_bot.mcp_server.storage import HEADER, ReservationEntry, ReservationFileStorage

TOKEN = "test-mcp-token-0123456789"


def _entry(rid="RSV-TEST0001", name="John Smith", car="wx 1234a"):
    return ReservationEntry(rid, name, car, "2026-12-01 10:00 - 2026-12-01 18:00", "2026-11-30T14:00:00+00:00")


def test_storage_writes_required_format_and_is_idempotent(tmp_path):
    storage = ReservationFileStorage(tmp_path / "ledger.txt")
    assert storage.append(_entry())["status"] == "recorded"
    assert storage.append(_entry())["status"] == "duplicate"
    lines = (tmp_path / "ledger.txt").read_text(encoding="utf-8").splitlines()
    assert lines == [
        HEADER.strip(),
        "John Smith | WX 1234A | 2026-12-01 10:00 - 2026-12-01 18:00 | 2026-11-30 14:00:00 UTC",
    ]
    assert storage.count() == 1 and storage.is_recorded("RSV-TEST0001")


@pytest.mark.parametrize(
    "bad",
    [
        _entry(name="John | Smith"),
        _entry(name="John\nFake | XX | line"),
        _entry(car="../../etc"),
        _entry(rid="../x"),
        ReservationEntry("RSV-TEST0002", "John", "AB123", "2026-12-01 18:00 - 2026-12-01 10:00", "2026-11-30T14:00"),
        ReservationEntry("RSV-TEST0003", "John", "AB123", "2026-12-01 10:00 - 2026-12-01 18:00", "yesterday"),
    ],
)
def test_storage_rejects_invalid_or_injected_data(tmp_path, bad):
    with pytest.raises(RecorderValidationError):
        LocalFileRecorder(ReservationFileStorage(tmp_path / "ledger.txt")).record(bad)
    assert not (tmp_path / "ledger.txt").exists()


def test_concurrent_writes_are_serialised(tmp_path):
    storage = ReservationFileStorage(tmp_path / "ledger.txt")
    threads = [threading.Thread(target=storage.append, args=(_entry(f"RSV-C{i:05d}"),)) for i in range(40)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    lines = (tmp_path / "ledger.txt").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 41 and all(line.count(" | ") == 3 for line in lines[1:])


def test_mcp_tools_in_process(tmp_path):
    storage = ReservationFileStorage(tmp_path / "ledger.txt")
    server = build_mcp_server(storage)

    async def scenario():
        async with Client(server) as client:
            tools = {t.name for t in (await client.list_tools()).tools}
            status = await client.call_tool("reservation_status", {"reservation_id": "RSV-TEST0001"})
            return tools, status.structured_content

    tools, status = anyio.run(scenario)
    assert tools == {"record_reservation", "reservation_status"}
    assert status["recorded"] is False
    assert McpRecorder(server).record(_entry())["status"] == "recorded"
    with pytest.raises(RecorderValidationError):
        McpRecorder(server).record(_entry(rid="RSV-TEST0009", name="Bad|Name"))


def test_http_app_requires_strong_token(settings):
    settings.mcp_auth_token = "short"
    with pytest.raises(RuntimeError):
        create_http_app(settings)


def test_http_app_authentication_and_rate_limit(settings, tmp_path):
    settings.mcp_allowed_hosts = ["testserver"]
    settings.mcp_rate_limit_per_minute = 3
    app = create_http_app(settings, ReservationFileStorage(tmp_path / "ledger.txt"))
    with TestClient(app) as client:
        assert client.get("/health").json()["status"] == "ok"
        assert client.post("/mcp", json={}).status_code == 401
        assert client.post("/mcp", json={}, headers={"Authorization": "Bearer wrong-token"}).status_code == 401
        authorised = client.post("/mcp", json={}, headers={"Authorization": f"Bearer {TOKEN}"})
        assert authorised.status_code not in (401, 429)
        assert client.post("/mcp", json={}, headers={"Authorization": f"Bearer {TOKEN}"}).status_code == 429


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_record_over_authenticated_streamable_http(settings, tmp_path):
    port = _free_port()
    settings.mcp_port = port
    storage = ReservationFileStorage(tmp_path / "ledger.txt")
    server = uvicorn.Server(uvicorn.Config(create_http_app(settings, storage), port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.time() + 10
        while not server.started and time.time() < deadline:
            time.sleep(0.05)
        url = f"http://127.0.0.1:{port}/mcp"
        assert McpRecorder(url, TOKEN).record(_entry())["status"] == "recorded"
        assert storage.count() == 1
        with pytest.raises(RecorderError):
            McpRecorder(url, "wrong-token-0123456789", attempts=1).record(_entry("RSV-TEST0002"))
        assert storage.count() == 1
    finally:
        server.should_exit = True
        thread.join(timeout=10)
