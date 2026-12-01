from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from parking_bot.config import Settings
from parking_bot.service import ParkingAssistant

ADMIN_KEY = "test-admin-key-123456"
MCP_TOKEN = "test-mcp-token-0123456789"


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None,
        llm_provider="none",
        embeddings_provider="hash",
        vector_store="memory",
        var_dir=tmp_path,
        recorder="mcp-inprocess",
        guardrails_use_nlp=False,
        admin_api_key=ADMIN_KEY,
        mcp_auth_token=MCP_TOKEN,
        admin_webhook_url=None,
        mcp_server_url=None,
    )


@pytest.fixture
def assistant(settings):
    instance = ParkingAssistant(settings, persistent=False)
    yield instance
    instance.close()


def future_period(days: int = 10, hours: int = 8) -> tuple[datetime, datetime]:
    start = (datetime.now() + timedelta(days=days)).replace(hour=9, minute=0, second=0, microsecond=0)
    return start, start + timedelta(hours=hours)


def reserve(assistant: ParkingAssistant, name="John Smith", plate="WX 1234A", days=10, space=""):
    """Run the reservation dialogue up to the escalation; returns the last ChatResult."""
    start, end = future_period(days)
    result = assistant.chat(f"I would like to book a {space} parking space".replace("  ", " "))
    sid = result.session_id
    for message in (name, plate, f"{start:%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M}", "yes"):
        result = assistant.chat(message, sid)
    return result
