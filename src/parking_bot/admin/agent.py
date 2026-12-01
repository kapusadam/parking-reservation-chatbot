"""Administrator agent (LangChain).

Responsibilities:
* compose a concise approval request for the human administrator (flags unusual requests),
* deliver it through the admin channel (REST queue, optionally pushed to a webhook such as Teams/Slack),
* interpret the administrator's reply - an explicit decision or free text such as "ok, go ahead" -
  into a structured :class:`AdminDecision`,
* compose the final notification for the customer.
"""

from __future__ import annotations

import logging
import re
import uuid
from datetime import datetime

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from parking_bot.admin.store import AdminRequestStore, ApprovalRequest
from parking_bot.llm import structured_output
from parking_bot.reservation import ReservationDetails

logger = logging.getLogger(__name__)

_APPROVE_WORDS = re.compile(
    r"(?i)\b(approve[sd]?|approval granted|accept(ed)?|confirm(ed)?|yes|ok(ay)?|go ahead|fine|granted|"
    r"allow(ed)?|lgtm)\b"
)
_REJECT_WORDS = re.compile(
    r"(?i)\b(reject(ed)?|refuse[sd]?|den(y|ied)|decline[sd]?|no|not|cannot|can't|full|block(ed)?)\b"
)


class AmbiguousDecisionError(ValueError):
    """The administrator's reply could not be interpreted as approve/reject."""


class AdminDecision(BaseModel):
    """Structured interpretation of the administrator's reply."""

    approved: bool = Field(description="True if the administrator approves the reservation")
    reason: str = Field("", description="Short reason/comment to pass on to the customer (may be empty)")
    decided_by: str = "admin"
    decided_at: datetime | None = None


class _LLMDecision(BaseModel):
    """Interpretation of an administrator reply to a parking reservation approval request."""

    decision: str = Field(description="'approve', 'reject' or 'unclear'")
    reason: str = Field("", description="Reason to tell the customer, in one short sentence (empty if none)")


_COMPOSE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an assistant that prepares parking reservation approval requests for a human administrator. "
            "Write a short, factual message (max 8 lines): the reservation details, current availability, any "
            "flags that need attention, and finish with: 'Reply APPROVE or REJECT (optionally with a reason).' "
            "Do not invent information.",
        ),
        (
            "human",
            "Request ID: {request_id}\n{summary}\nDuration: {duration}\nAvailability for the period: {availability}\n"
            "Flags: {flags}",
        ),
    ]
)
_INTERPRET_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "An administrator replied to a parking reservation approval request. Decide whether the reply approves "
            "or rejects the reservation. If it is not clear, answer 'unclear'.",
        ),
        ("human", "Administrator reply: {reply}"),
    ]
)


class WebhookNotifier:
    """Push admin notifications to an incoming webhook (Teams/Slack compatible ``{"text": ...}`` payload)."""

    def __init__(self, url: str, timeout: float = 5.0) -> None:
        self.url = url
        self.timeout = timeout

    def notify(self, request: ApprovalRequest) -> None:
        try:
            httpx.post(self.url, json={"text": request.message, "request_id": request.request_id}, timeout=self.timeout)
        except httpx.HTTPError as exc:
            logger.warning("Admin webhook notification failed (request stays in the REST queue): %s", exc)


class AdminAgent:
    def __init__(
        self, store: AdminRequestStore, llm: BaseChatModel | None = None, notifier: WebhookNotifier | None = None
    ) -> None:
        self.store = store
        self.notifier = notifier
        self._compose_chain = (_COMPOSE_PROMPT | llm | StrOutputParser()) if llm else None
        decision_model = structured_output(llm, _LLMDecision)
        self._interpret_chain = (_INTERPRET_PROMPT | decision_model) if decision_model else None

    # --- outgoing: request to the administrator ----------------------------------------------
    @staticmethod
    def flags(details: ReservationDetails, free_spaces: int, now: datetime | None = None) -> list[str]:
        now = now or datetime.now()
        flags = []
        if details.start and (details.start - now).total_seconds() < 2 * 3600:
            flags.append("short notice (starts within 2 hours)")
        if details.start and details.end and (details.end - details.start).days >= 7:
            flags.append("long stay (7 days or more)")
        if details.start and details.end and details.start.date() != details.end.date():
            flags.append("overnight parking")
        if free_spaces <= 2:
            flags.append(f"low availability ({free_spaces} free)")
        return flags

    def compose_request(self, request_id: str, details: ReservationDetails, availability: dict) -> str:
        free = availability.get("free", 0)
        flags = self.flags(details, free)
        duration = details.end - details.start if details.start and details.end else None
        availability_text = f"{free} of {availability.get('total', '?')} {details.space_type} spaces free"
        if self._compose_chain is not None:
            try:
                return self._compose_chain.invoke(
                    {
                        "request_id": request_id,
                        "summary": details.summary(),
                        "duration": str(duration),
                        "availability": availability_text,
                        "flags": ", ".join(flags) or "none",
                    }
                ).strip()
            except Exception as exc:
                logger.warning("LLM failed to compose admin request, using template: %s", exc)
        return (
            f"New parking reservation request {request_id}\n{details.summary()}\nDuration: {duration}\n"
            f"Availability: {availability_text}\nFlags: {', '.join(flags) or 'none'}\n"
            "Reply APPROVE or REJECT (optionally with a reason)."
        )

    def submit(self, thread_id: str, details: ReservationDetails, availability: dict) -> ApprovalRequest:
        request_id = f"RSV-{uuid.uuid4().hex[:8].upper()}"
        request = ApprovalRequest(
            request_id=request_id,
            thread_id=thread_id,
            reservation=details.model_dump(mode="json"),
            message=self.compose_request(request_id, details, availability),
        )
        self.store.create(request)
        if self.notifier:
            self.notifier.notify(request)
        logger.info("Reservation request %s escalated to the administrator", request_id)
        return request

    # --- incoming: administrator reply -------------------------------------------------------
    def interpret(self, decision: str | None = None, comment: str | None = None, admin: str = "admin") -> AdminDecision:
        """Turn the admin reply into a decision. ``decision`` wins over free-text ``comment``."""
        comment = (comment or "").strip()
        explicit = (decision or "").strip().lower()
        if explicit in ("approve", "approved", "confirm", "confirmed", "accept", "yes"):
            return AdminDecision(approved=True, reason=comment, decided_by=admin, decided_at=datetime.now())
        if explicit in ("reject", "rejected", "refuse", "refused", "deny", "denied", "decline", "no"):
            return AdminDecision(approved=False, reason=comment, decided_by=admin, decided_at=datetime.now())
        if explicit:
            raise AmbiguousDecisionError(f"Unknown decision '{decision}'. Use 'approve' or 'reject'.")
        if not comment:
            raise AmbiguousDecisionError("Provide a decision ('approve'/'reject') or a reply message.")

        if self._interpret_chain is not None:
            try:
                result = self._interpret_chain.invoke({"reply": comment})
                if isinstance(result, _LLMDecision) and result.decision.lower() in ("approve", "reject"):
                    return AdminDecision(
                        approved=result.decision.lower() == "approve",
                        reason=result.reason or "",
                        decided_by=admin,
                        decided_at=datetime.now(),
                    )
                if isinstance(result, _LLMDecision):
                    raise AmbiguousDecisionError("The reply is ambiguous - please answer APPROVE or REJECT.")
            except AmbiguousDecisionError:
                raise
            except Exception as exc:
                logger.warning("LLM failed to interpret admin reply, using keywords: %s", exc)

        approve, reject = bool(_APPROVE_WORDS.search(comment)), bool(_REJECT_WORDS.search(comment))
        if approve == reject:
            raise AmbiguousDecisionError("The reply is ambiguous - please answer APPROVE or REJECT.")
        return AdminDecision(
            approved=approve,
            reason="" if approve else comment,
            decided_by=admin,
            decided_at=datetime.now(),
        )

    # --- customer notification ---------------------------------------------------------------
    @staticmethod
    def user_message(details: ReservationDetails, request_id: str, decision: AdminDecision, record: dict | None) -> str:
        if not decision.approved:
            reason = decision.reason.strip()
            if reason and reason[-1] not in ".!?":
                reason += "."
            reason = f" Reason: {reason}" if reason else ""
            return (
                f"Unfortunately, your reservation request {request_id} was declined by the administrator.{reason} "
                "You are welcome to try a different period or space type."
            )
        if record and record.get("status") in ("recorded", "duplicate"):
            space = f" Your space: {record['space_id']}." if record.get("space_id") else ""
            return (
                f"Good news, {details.first_name}! Your reservation {request_id} has been approved and confirmed.\n"
                f"{details.summary()}\n{space.strip()}\nPlease drive in with the registered car - the barrier "
                "recognises your plate automatically."
            ).replace("\n\n", "\n")
        if record and record.get("status") == "no_space":
            return (
                f"Your reservation {request_id} was approved, but unfortunately all {details.space_type} spaces for "
                "that period were booked in the meantime. Please try a different period - sorry for the trouble!"
            )
        return (
            f"Your reservation {request_id} was approved by the administrator, but we could not finalise it "
            "automatically. Our staff has been notified and will contact you shortly."
        )
