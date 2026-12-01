"""Stage 4 - LangGraph orchestration of the whole pipeline.

::

    START -> input_guard -> chatbot -> admin_request -> admin_review (interrupt: human) -> record -> notify -> END
                  |            |                               |
                  v            v                               +-- rejected --------------------> notify
                 END          END (waiting for next user message)

* ``chatbot``       - RAG agent: answers questions and collects reservation details (stage 1).
* ``admin_request`` - admin agent composes and escalates the approval request (stage 2).
* ``admin_review``  - pauses the graph with ``interrupt()`` until the administrator decides (human-in-the-loop);
                      the run is checkpointed, so approval may take minutes or days and survives restarts.
* ``record``        - books the space and writes the reservation through the MCP server (stage 3).
* ``notify``        - informs the customer about the outcome.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph, add_messages
from langgraph.types import interrupt

from parking_bot.admin import AdminAgent, AdminDecision
from parking_bot.chatbot import ParkingChatbot
from parking_bot.dynamic_db import ParkingDatabase
from parking_bot.guardrails import Guardrails
from parking_bot.mcp_server.client import RecorderError, ReservationRecorder
from parking_bot.mcp_server.storage import ReservationEntry
from parking_bot.reservation import ReservationDetails


class ParkingState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]
    stage: str
    reservation: dict | None
    awaiting_field: str | None
    request_id: str | None
    decision: dict | None
    record: dict | None
    last_intent: str | None
    blocked: bool


@dataclass
class GraphComponents:
    chatbot: ParkingChatbot
    admin_agent: AdminAgent
    recorder: ReservationRecorder
    db: ParkingDatabase
    guardrails: Guardrails


def _last_human_text(state: ParkingState) -> str:
    for message in reversed(state.get("messages", [])):
        if isinstance(message, HumanMessage):
            return str(message.content)
    return ""


def user_allow_list(state: ParkingState, guardrails: Guardrails) -> list[str]:
    """Values the user disclosed themselves may be echoed back; everything else is redacted."""
    allow: list[str] = []
    reservation = state.get("reservation") or {}
    allow += [str(v) for k, v in reservation.items() if k in ("first_name", "last_name", "car_number") and v]
    for message in state.get("messages", []):
        if isinstance(message, HumanMessage):
            allow += [f.text for f in guardrails.detector.detect(str(message.content))]
    return allow


def record_reservation(
    components: GraphComponents, request_id: str, details: ReservationDetails, approved_at: datetime
) -> dict[str, Any]:
    """Book a space in the SQL database and write the ledger entry through the MCP server."""
    space_id = components.db.book(details.space_type, details.start, details.end, booking_id=request_id)
    if space_id is None:
        result: dict[str, Any] = {"status": "no_space"}
    else:
        entry = ReservationEntry(
            reservation_id=request_id,
            name=details.full_name,
            car_number=details.car_number or "",
            reservation_period=details.period,
            approval_time=approved_at.astimezone().isoformat(),
        )
        try:
            result = {**components.recorder.record(entry), "space_id": space_id}
        except RecorderError as exc:
            result = {"status": "failed", "error": str(exc), "space_id": space_id}
    store_status = {"recorded": "recorded", "duplicate": "recorded"}.get(result["status"], "failed")
    components.admin_agent.store.set_record_status(request_id, store_status, result)
    return result


def build_graph(components: GraphComponents, checkpointer=None):
    def say(state: ParkingState, text: str, **kwargs) -> AIMessage:
        guard = components.guardrails
        return AIMessage(guard.sanitize_output(text, allow=user_allow_list(state, guard)).text, **kwargs)

    def input_guard(state: ParkingState) -> dict:
        verdict = components.guardrails.check_input(_last_human_text(state))
        if not verdict.allowed:
            return {"blocked": True, "messages": [AIMessage(verdict.message, name="guardrails")]}
        return {"blocked": False}

    def chatbot(state: ParkingState) -> dict:
        history = [m for m in state.get("messages", [])[:-1] if isinstance(m, HumanMessage | AIMessage)]
        turn = components.chatbot.handle(
            _last_human_text(state),
            stage=state.get("stage") or "info",
            reservation=state.get("reservation"),
            awaiting=state.get("awaiting_field"),
            history=history,
        )
        new_state: ParkingState = {**state, "reservation": turn.reservation}
        return {
            "messages": [say(new_state, turn.reply, name="parkbot", response_metadata={"sources": turn.sources})],
            "stage": turn.stage,
            "reservation": turn.reservation,
            "awaiting_field": turn.awaiting_field,
            "last_intent": turn.intent,
        }

    def admin_request(state: ParkingState, config: RunnableConfig) -> dict:
        details = ReservationDetails(**state["reservation"])
        availability = components.db.availability(details.start, details.end, details.space_type)
        request = components.admin_agent.submit(
            config["configurable"]["thread_id"], details, availability.get(details.space_type, {})
        )
        text = (
            f"Your reservation request {request.request_id} has been sent to the administrator. "
            "I'll let you know here as soon as it is approved."
        )
        return {
            "request_id": request.request_id,
            "stage": "awaiting_admin",
            "decision": None,
            "record": None,
            "messages": [say(state, text, name="parkbot")],
        }

    def admin_review(state: ParkingState) -> dict:
        # Pauses the run until Command(resume=AdminDecision) is sent by the admin API/CLI.
        response = interrupt(
            {"type": "admin_approval", "request_id": state["request_id"], "reservation": state["reservation"]}
        )
        decision = AdminDecision.model_validate(response)
        return {"decision": decision.model_dump(mode="json")}

    def record(state: ParkingState) -> dict:
        decision = AdminDecision.model_validate(state["decision"])
        details = ReservationDetails(**state["reservation"])
        result = record_reservation(components, state["request_id"], details, decision.decided_at or datetime.now())
        return {"record": result}

    def notify(state: ParkingState) -> dict:
        decision = AdminDecision.model_validate(state["decision"])
        details = ReservationDetails(**state["reservation"])
        text = components.admin_agent.user_message(details, state["request_id"], decision, state.get("record"))
        return {
            "messages": [say(state, text, name="parkbot")],
            "stage": "info",
            "reservation": None,
            "awaiting_field": None,
        }

    graph = StateGraph(ParkingState)
    graph.add_node("input_guard", input_guard)
    graph.add_node("chatbot", chatbot)
    graph.add_node("admin_request", admin_request)
    graph.add_node("admin_review", admin_review)
    graph.add_node("record", record)
    graph.add_node("notify", notify)

    graph.add_edge(START, "input_guard")
    graph.add_conditional_edges("input_guard", lambda s: END if s.get("blocked") else "chatbot", ["chatbot", END])
    graph.add_conditional_edges(
        "chatbot", lambda s: "admin_request" if s.get("stage") == "submitting" else END, ["admin_request", END]
    )
    graph.add_edge("admin_request", "admin_review")
    graph.add_conditional_edges(
        "admin_review", lambda s: "record" if s["decision"]["approved"] else "notify", ["record", "notify"]
    )
    graph.add_edge("record", "notify")
    graph.add_edge("notify", END)
    return graph.compile(checkpointer=checkpointer)
