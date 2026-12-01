"""Application service: wires all components together and exposes chat / admin operations."""

from __future__ import annotations

import logging
import sqlite3
import threading
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command

from parking_bot.admin import AdminAgent, AdminDecision, AdminRequestStore, ApprovalRequest, WebhookNotifier
from parking_bot.chatbot import ParkingChatbot
from parking_bot.config import Settings
from parking_bot.dynamic_db import ParkingDatabase
from parking_bot.graph import GraphComponents, build_graph, record_reservation, user_allow_list
from parking_bot.guardrails import Guardrails, PIIDetector
from parking_bot.knowledge import KnowledgeRetriever, KnowledgeStore, build_store, ingest
from parking_bot.llm import build_chat_model, build_embeddings
from parking_bot.mcp_server.client import ReservationRecorder, build_recorder
from parking_bot.reservation import ReservationDetails

logger = logging.getLogger(__name__)

_UNSET: Any = object()


class RequestNotFoundError(KeyError):
    pass


class RequestConflictError(RuntimeError):
    pass


@dataclass
class ChatResult:
    session_id: str
    replies: list[str]
    stage: str
    request_id: str | None = None
    reservation: dict | None = None
    sources: list[str] = field(default_factory=list)


@dataclass
class DecisionResult:
    request: ApprovalRequest
    user_messages: list[str]
    record: dict | None


class ParkingAssistant:
    def __init__(
        self,
        settings: Settings,
        *,
        store: KnowledgeStore | None = None,
        llm: Any = _UNSET,
        recorder: ReservationRecorder | None = None,
        checkpointer: Any = None,
        persistent: bool = True,
    ) -> None:
        self.settings = settings
        self.guardrails = Guardrails(
            PIIDetector(settings.guardrails_use_nlp, settings.spacy_model), public_values=settings.public_contacts
        )
        self.embeddings = build_embeddings(settings)
        self.store = store or build_store(settings)
        if self.store.count() == 0:
            ingest(settings, self.store, self.embeddings, self.guardrails)
        self.retriever = KnowledgeRetriever(store=self.store, embeddings=self.embeddings, k=settings.retrieval_k)
        self.llm = build_chat_model(settings) if llm is _UNSET else llm

        self.db = ParkingDatabase(settings.path("sqlite_path") if persistent else ":memory:")
        self.admin_store = AdminRequestStore(settings.path("admin_db_path") if persistent else ":memory:")
        notifier = WebhookNotifier(settings.admin_webhook_url) if settings.admin_webhook_url else None
        self.admin_agent = AdminAgent(self.admin_store, self.llm, notifier)
        self.chatbot = ParkingChatbot(self.retriever, self.db, self.llm)
        self.recorder = recorder or build_recorder(settings)

        self._checkpoint_conn = None
        if checkpointer is None:
            if persistent:
                self._checkpoint_conn = sqlite3.connect(str(settings.path("checkpoint_path")), check_same_thread=False)
                checkpointer = SqliteSaver(self._checkpoint_conn)
            else:
                checkpointer = InMemorySaver()
        self.components = GraphComponents(self.chatbot, self.admin_agent, self.recorder, self.db, self.guardrails)
        self.graph = build_graph(self.components, checkpointer)

        self._locks: dict[str, threading.Lock] = defaultdict(threading.Lock)
        self._locks_guard = threading.Lock()

    def _lock(self, session_id: str) -> threading.Lock:
        with self._locks_guard:
            return self._locks[session_id]

    @staticmethod
    def _config(session_id: str) -> dict:
        return {"configurable": {"thread_id": session_id}}

    def _awaiting_admin(self, session_id: str) -> bool:
        snapshot = self.graph.get_state(self._config(session_id))
        return "admin_review" in (snapshot.next or ())

    # --- user side -------------------------------------------------------------------------
    def chat(self, message: str, session_id: str | None = None) -> ChatResult:
        session_id = session_id or uuid.uuid4().hex
        config = self._config(session_id)
        with self._lock(session_id):
            snapshot = self.graph.get_state(config)
            values = snapshot.values or {}
            if "admin_review" in (snapshot.next or ()):
                return self._chat_while_pending(message, session_id, values)
            before = len(values.get("messages", []))
            result = self.graph.invoke({"messages": [HumanMessage(message)]}, config)
        new_messages = [m for m in result["messages"][before:] if isinstance(m, AIMessage)]
        sources = [s for m in new_messages for s in (m.response_metadata or {}).get("sources", [])]
        return ChatResult(
            session_id=session_id,
            replies=[str(m.content) for m in new_messages],
            stage=result.get("stage", "info"),
            request_id=result.get("request_id"),
            reservation=result.get("reservation"),
            sources=list(dict.fromkeys(sources)),
        )

    def _chat_while_pending(self, message: str, session_id: str, values: dict) -> ChatResult:
        """While the graph is paused for the admin, questions are still answered (without changing state)."""
        request_id = values.get("request_id")
        status = f"Your reservation request {request_id} is still waiting for the administrator's approval."
        verdict = self.guardrails.check_input(message)
        sources: list[str] = []
        if not verdict.allowed:
            reply = verdict.message or status
        elif self.chatbot.classify(message, "info") == "info":
            answer = self.chatbot.answer(message)
            sources = answer.sources
            allow = user_allow_list(values, self.guardrails)
            reply = self.guardrails.sanitize_output(f"{answer.text}\n\n({status})", allow=allow).text
        else:
            reply = status + " I'll let you know as soon as there is a decision."
        return ChatResult(session_id, [reply], "awaiting_admin", request_id, values.get("reservation"), sources)

    def messages(self, session_id: str) -> list[dict]:
        values = self.graph.get_state(self._config(session_id)).values or {}
        role = {HumanMessage: "user", AIMessage: "assistant"}
        return [
            {"role": role.get(type(m), "system"), "content": str(m.content)}
            for m in values.get("messages", [])
            if type(m) in role
        ]

    def session_state(self, session_id: str) -> dict:
        snapshot = self.graph.get_state(self._config(session_id))
        values = snapshot.values or {}
        return {
            "stage": "awaiting_admin" if "admin_review" in (snapshot.next or ()) else values.get("stage", "info"),
            "request_id": values.get("request_id"),
            "reservation": values.get("reservation"),
        }

    # --- admin side ------------------------------------------------------------------------
    def pending_requests(self) -> list[ApprovalRequest]:
        return self.admin_store.list("pending")

    def get_request(self, request_id: str) -> ApprovalRequest:
        request = self.admin_store.get(request_id)
        if request is None:
            raise RequestNotFoundError(request_id)
        return request

    def decide(
        self, request_id: str, decision: str | None = None, comment: str | None = None, admin: str = "admin"
    ) -> DecisionResult:
        request = self.get_request(request_id)
        if request.status != "pending":
            raise RequestConflictError(f"Request {request_id} is already {request.status}.")
        interpreted: AdminDecision = self.admin_agent.interpret(decision, comment, admin)

        config = self._config(request.thread_id)
        with self._lock(request.thread_id):
            if not self._awaiting_admin(request.thread_id):
                raise RequestConflictError(f"Conversation for {request_id} is not waiting for a decision.")
            claimed = self.admin_store.decide(request_id, interpreted.approved, interpreted.reason or comment, admin)
            if claimed is None:
                raise RequestConflictError(f"Request {request_id} was decided concurrently.")
            before = len(self.graph.get_state(config).values.get("messages", []))
            result = self.graph.invoke(Command(resume=interpreted.model_dump(mode="json")), config)
        messages = [str(m.content) for m in result["messages"][before:] if isinstance(m, AIMessage)]
        return DecisionResult(self.get_request(request_id), messages, result.get("record"))

    def retry_record(self, request_id: str) -> dict:
        """Retry writing an approved reservation whose recording failed (idempotent)."""
        request = self.get_request(request_id)
        if request.status != "approved" or request.record_status == "recorded":
            raise RequestConflictError(
                f"Request {request_id} does not need recording (status {request.record_status})."
            )
        details = ReservationDetails(**request.reservation)
        result = record_reservation(self.components, request_id, details, request.decided_at or datetime.now())
        if result["status"] in ("recorded", "duplicate"):
            text = self.admin_agent.user_message(
                details, request_id, AdminDecision(approved=True, decided_by=request.decided_by or "admin"), result
            )
            with self._lock(request.thread_id):
                self.graph.update_state(
                    self._config(request.thread_id), {"messages": [AIMessage(text, name="parkbot")]}
                )
        return result

    def close(self) -> None:
        self.store.close()
        self.db.close()
        self.admin_store.close()
        if self._checkpoint_conn is not None:
            self._checkpoint_conn.close()
