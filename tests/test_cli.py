import json

import pytest

from parking_bot import cli
from parking_bot.config import get_settings


@pytest.fixture
def offline_env(monkeypatch, tmp_path):
    for key, value in {
        "LLM_PROVIDER": "none",
        "EMBEDDINGS_PROVIDER": "hash",
        "VECTOR_STORE": "memory",
        "GUARDRAILS_USE_NLP": "false",
        "VAR_DIR": str(tmp_path / "var"),
        "RECORDER": "mcp-inprocess",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.chdir(tmp_path)  # no .env file is picked up
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def test_parser_defines_all_commands():
    parser = cli.build_parser()
    for command in ("ingest", "chat", "serve-api", "serve-mcp", "evaluate", "load-test", "graph"):
        assert parser.parse_args([command]).command == command
    args = parser.parse_args(["admin", "approve", "RSV-1234ABCD", "--comment", "ok"])
    assert (args.action, args.request_id, args.comment) == ("approve", "RSV-1234ABCD", "ok")


def test_admin_decision_requires_request_id():
    with pytest.raises(SystemExit, match="request_id is required"):
        cli.main(["admin", "approve"])


def test_graph_command_prints_mermaid_workflow(capsys):
    cli.main(["graph"])
    out = capsys.readouterr().out
    assert "admin_review" in out and "record --> notify" in out


def test_ingest_command_reports_statistics(offline_env, capsys):
    cli.main(["ingest"])
    stats = json.loads(capsys.readouterr().out)
    assert stats["vector_store"] == "InMemoryKnowledgeStore" and stats["chunks"] > 0 and stats["internal_chunks"] > 0


def test_console_chat_with_inline_admin_approval(offline_env, monkeypatch, capsys):
    from datetime import datetime, timedelta

    start = (datetime.now() + timedelta(days=5)).replace(hour=9, minute=0)
    inputs = iter(
        [
            "I want to book a parking space",
            "Anna Nowak",
            "KR 777XY",
            f"{start:%Y-%m-%d %H:%M} to {start + timedelta(hours=8):%Y-%m-%d %H:%M}",
            "yes",
            "hmm",  # ambiguous admin reply is rejected by the admin agent
            "approve",
            "quit",
        ]
    )
    monkeypatch.setattr("builtins.input", lambda prompt="": next(inputs))
    cli.main(["chat"])
    out = capsys.readouterr().out
    assert "[ADMIN CHANNEL]" in out and "ambiguous" in out and "approved and confirmed" in out
    ledger = (offline_env / "var" / "confirmed_reservations.txt").read_text(encoding="utf-8")
    assert "Anna Nowak | KR 777XY" in ledger
