"""Command-line interface: ``parking-bot <command>``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from parking_bot.config import get_settings


def _assistant(args):
    from parking_bot.service import ParkingAssistant

    return ParkingAssistant(get_settings())


def cmd_ingest(args) -> None:
    from parking_bot.guardrails import Guardrails, PIIDetector
    from parking_bot.knowledge import build_store, ingest
    from parking_bot.llm import build_embeddings

    settings = get_settings()
    store = build_store(settings)
    guard = Guardrails(PIIDetector(settings.guardrails_use_nlp, settings.spacy_model), settings.public_contacts)
    stats = ingest(settings, store, build_embeddings(settings), guard)
    print(json.dumps({"vector_store": type(store).__name__, **stats}, indent=2))
    store.close()


def cmd_chat(args) -> None:
    """Interactive console demo. The administrator is simulated in the same console unless --no-admin."""
    assistant = _assistant(args)
    print("ParkBot - type 'quit' to exit.\n")
    session_id = None
    try:
        while True:
            try:
                message = input("you> ").strip()
            except EOFError:
                break
            if message.lower() in ("quit", "exit"):
                break
            if not message:
                continue
            result = assistant.chat(message, session_id)
            session_id = result.session_id
            for reply in result.replies:
                print(f"bot> {reply}\n")
            if result.stage == "awaiting_admin" and not args.no_admin:
                request = assistant.get_request(result.request_id)
                print("-" * 70 + f"\n[ADMIN CHANNEL] {request.message}\n" + "-" * 70)
                while True:
                    reply = input("admin> ").strip()
                    try:
                        decision = assistant.decide(request.request_id, comment=reply, admin="console-admin")
                        break
                    except ValueError as exc:
                        print(f"[admin agent] {exc}")
                for text in decision.user_messages:
                    print(f"bot> {text}\n")
    finally:
        assistant.close()


def cmd_serve_api(args) -> None:
    from parking_bot.api import main

    main()


def cmd_serve_mcp(args) -> None:
    from parking_bot.mcp_server.server import main

    main()


def cmd_admin(args) -> None:
    import httpx

    settings = get_settings()
    headers = {"X-API-Key": settings.admin_api_key}
    base = args.api_url.rstrip("/")
    if args.action == "list":
        response = httpx.get(
            f"{base}/admin/requests", params={"status": args.status} if args.status else None, headers=headers
        )
    elif args.action == "show":
        response = httpx.get(f"{base}/admin/requests/{args.request_id}", headers=headers)
    else:
        payload = {"decision": args.action, "comment": args.comment, "admin": args.admin}
        response = httpx.post(
            f"{base}/admin/requests/{args.request_id}/decision", json=payload, headers=headers, timeout=60
        )
    if response.status_code >= 400:
        sys.exit(f"Error {response.status_code}: {response.text}")
    data = response.json()
    if args.action == "list":
        for item in data:
            print(f"{item['request_id']}  {item['status']:<9} {item['record_status']:<14} {item['created_at']}")
            if item["status"] == "pending":
                print("    " + item["message"].replace("\n", "\n    "))
    else:
        print(json.dumps(data, indent=2))


def cmd_evaluate(args) -> None:
    from parking_bot.evaluation.rag_eval import run_evaluation, write_report

    assistant = _assistant(args)
    dataset = Path(args.dataset) if args.dataset else assistant.settings.data_dir / "eval" / "eval_dataset.json"
    try:
        report = run_evaluation(assistant, dataset)
        md, _ = write_report(report, Path(args.output))
        print(md.read_text(encoding="utf-8"))
    finally:
        assistant.close()


def cmd_load_test(args) -> None:
    from parking_bot.evaluation.load_test import run_load_test, write_load_report
    from parking_bot.mcp_server.client import McpRecorder

    assistant = _assistant(args)
    settings = assistant.settings
    recorder = McpRecorder(args.mcp_url, settings.mcp_auth_token) if args.mcp_url else assistant.recorder
    try:
        result = run_load_test(
            assistant, recorder, args.sessions, args.turns, args.reservations, args.mcp_calls, args.workers
        )
        print(write_load_report(result, Path(args.output)).read_text(encoding="utf-8"))
    finally:
        assistant.close()


def cmd_graph(args) -> None:
    from langgraph.checkpoint.memory import InMemorySaver

    from parking_bot.graph import build_graph

    print(build_graph(components=None, checkpointer=InMemorySaver()).get_graph().draw_mermaid())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="parking-bot", description="CityPark parking reservation assistant")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("ingest", help="load static documents into the vector database").set_defaults(func=cmd_ingest)
    chat = sub.add_parser("chat", help="interactive console chat (with simulated admin)")
    chat.add_argument("--no-admin", action="store_true", help="do not ask for the admin decision inline")
    chat.set_defaults(func=cmd_chat)
    sub.add_parser("serve-api", help="run the REST API + web UI").set_defaults(func=cmd_serve_api)
    sub.add_parser("serve-mcp", help="run the MCP reservation server").set_defaults(func=cmd_serve_mcp)

    admin = sub.add_parser("admin", help="administrator commands (via the REST API)")
    admin.add_argument("action", choices=["list", "show", "approve", "reject"])
    admin.add_argument("request_id", nargs="?")
    admin.add_argument("--comment")
    admin.add_argument("--status", choices=["pending", "approved", "rejected"])
    admin.add_argument("--admin", default="cli-admin")
    admin.add_argument("--api-url", default="http://127.0.0.1:8000")
    admin.set_defaults(func=cmd_admin)

    evaluate = sub.add_parser("evaluate", help="evaluate retrieval, answers, guardrails and latency")
    evaluate.add_argument("--dataset", help="default: $DATA_DIR/eval/eval_dataset.json")
    evaluate.add_argument("--output", default="reports")
    evaluate.set_defaults(func=cmd_evaluate)

    load = sub.add_parser("load-test", help="load test chatbot, admin approval and MCP recording")
    load.add_argument("--sessions", type=int, default=20)
    load.add_argument("--turns", type=int, default=5)
    load.add_argument("--reservations", type=int, default=20)
    load.add_argument("--mcp-calls", type=int, default=100)
    load.add_argument("--workers", type=int, default=8)
    load.add_argument("--mcp-url", help="test a running MCP server over HTTP instead of the configured recorder")
    load.add_argument("--output", default="reports")
    load.set_defaults(func=cmd_load_test)

    sub.add_parser("graph", help="print the LangGraph workflow as a Mermaid diagram").set_defaults(func=cmd_graph)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    if args.command == "admin" and args.action in ("show", "approve", "reject") and not args.request_id:
        sys.exit("request_id is required for this action")
    args.func(args)


if __name__ == "__main__":
    main()
