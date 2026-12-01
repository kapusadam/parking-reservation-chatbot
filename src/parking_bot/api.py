"""REST API: user chat endpoints and the administrator (human-in-the-loop) endpoints."""

from __future__ import annotations

import hmac
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, status
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from parking_bot.admin import AmbiguousDecisionError, ApprovalRequest
from parking_bot.config import Settings, get_settings
from parking_bot.service import ParkingAssistant, RequestConflictError, RequestNotFoundError

logger = logging.getLogger(__name__)
_UI = Path(__file__).with_name("static") / "index.html"
SESSION_ID = r"^[A-Za-z0-9_-]{8,64}$"


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    session_id: str | None = Field(None, pattern=SESSION_ID)


class ChatResponse(BaseModel):
    session_id: str
    replies: list[str]
    stage: str
    request_id: str | None = None
    reservation: dict | None = None
    sources: list[str] = []


class DecisionRequest(BaseModel):
    decision: Literal["approve", "reject"] | None = None
    comment: str | None = Field(None, max_length=500)
    admin: str = Field("admin", min_length=1, max_length=64)


class DecisionResponse(BaseModel):
    request: ApprovalRequest
    user_messages: list[str]
    record: dict | None


def create_app(assistant: ParkingAssistant | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or (assistant.settings if assistant else get_settings())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        owned = app.state.assistant is None
        if owned:
            app.state.assistant = ParkingAssistant(settings)
        yield
        if owned:
            app.state.assistant.close()

    app = FastAPI(title="CityPark ParkBot API", version="1.0.0", lifespan=lifespan)
    app.state.assistant = assistant

    def get_assistant() -> ParkingAssistant:
        return app.state.assistant

    def require_admin(x_api_key: str = Header("", alias="X-API-Key")) -> None:
        expected = settings.admin_api_key
        if not expected:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Admin API disabled: ADMIN_API_KEY is not set.")
        if not hmac.compare_digest(x_api_key.encode(), expected.encode()):
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Invalid admin API key.")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def ui() -> str:
        return _UI.read_text(encoding="utf-8")

    @app.get("/health")
    def health(a: ParkingAssistant = Depends(get_assistant)) -> dict:
        return {
            "status": "ok",
            "llm": a.settings.resolved_llm_provider(),
            "vector_store": type(a.store).__name__,
            "chunks": a.store.count(),
        }

    # --- user ----------------------------------------------------------------------------
    @app.post("/chat", response_model=ChatResponse)
    def chat(body: ChatRequest, a: ParkingAssistant = Depends(get_assistant)) -> ChatResponse:
        result = a.chat(body.message, body.session_id)
        return ChatResponse(**result.__dict__)

    @app.get("/chat/{session_id}/messages")
    def messages(session_id: str, a: ParkingAssistant = Depends(get_assistant)) -> dict:
        return {"session_id": session_id, **a.session_state(session_id), "messages": a.messages(session_id)}

    # --- administrator -------------------------------------------------------------------
    admin = [Depends(require_admin)]

    @app.get("/admin/requests", dependencies=admin, response_model=list[ApprovalRequest])
    def list_requests(
        status_filter: Literal["pending", "approved", "rejected"] | None = Query(None, alias="status"),
        a: ParkingAssistant = Depends(get_assistant),
    ) -> list[ApprovalRequest]:
        return a.admin_store.list(status_filter)

    @app.get("/admin/requests/{request_id}", dependencies=admin, response_model=ApprovalRequest)
    def get_request(request_id: str, a: ParkingAssistant = Depends(get_assistant)) -> ApprovalRequest:
        try:
            return a.get_request(request_id)
        except RequestNotFoundError as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"Request {request_id} not found.") from exc

    @app.post("/admin/requests/{request_id}/decision", dependencies=admin, response_model=DecisionResponse)
    def decide(
        request_id: str, body: DecisionRequest, a: ParkingAssistant = Depends(get_assistant)
    ) -> DecisionResponse:
        try:
            result = a.decide(request_id, body.decision, body.comment, body.admin)
        except RequestNotFoundError as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"Request {request_id} not found.") from exc
        except RequestConflictError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc
        except AmbiguousDecisionError as exc:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from exc
        return DecisionResponse(request=result.request, user_messages=result.user_messages, record=result.record)

    @app.post("/admin/requests/{request_id}/retry-record", dependencies=admin)
    def retry_record(request_id: str, a: ParkingAssistant = Depends(get_assistant)) -> dict:
        try:
            return a.retry_record(request_id)
        except RequestNotFoundError as exc:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"Request {request_id} not found.") from exc
        except RequestConflictError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from exc

    return app


def main() -> None:
    import uvicorn

    settings = get_settings()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    uvicorn.run(create_app(settings=settings), host=settings.api_host, port=settings.api_port)


if __name__ == "__main__":
    main()
