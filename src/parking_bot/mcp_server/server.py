"""MCP server (official MCP Python SDK, Streamable HTTP transport) for processing confirmed reservations.

Security:
* bearer-token authentication on every MCP request (constant-time comparison); the server refuses to
  start without a strong token,
* per-client rate limiting,
* DNS-rebinding protection (Host/Origin validation) and request-body size limits from the SDK,
* strict input validation; the output file path is fixed by configuration (no client-controlled paths),
* idempotent writes (same reservation id is recorded once) guarded by a cross-process file lock.

Run with ``parking-bot serve-mcp`` (or ``python -m parking_bot.mcp_server.server``).
"""

from __future__ import annotations

import hmac
import json
import logging
import threading
import time
from collections import defaultdict, deque
from typing import Literal

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.transport_security import TransportSecuritySettings
from pydantic import BaseModel
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from parking_bot.config import Settings, get_settings
from parking_bot.mcp_server.storage import ReservationEntry, ReservationFileStorage, ValidationError

logger = logging.getLogger(__name__)

MIN_TOKEN_LENGTH = 16
TOOL_NAME = "record_reservation"
VALIDATION_PREFIX = "VALIDATION_ERROR:"


class RecordResult(BaseModel):
    status: Literal["recorded", "duplicate"]
    reservation_id: str
    entry: str | None = None


class StatusResult(BaseModel):
    reservation_id: str
    recorded: bool


def build_mcp_server(storage: ReservationFileStorage) -> MCPServer:
    server = MCPServer(
        "parking-reservations",
        instructions="Records administrator-approved parking reservations to the reservations ledger file.",
        version="1.0.0",
    )

    @server.tool(name=TOOL_NAME)
    def record_reservation(
        reservation_id: str, name: str, car_number: str, reservation_period: str, approval_time: str
    ) -> RecordResult:
        """Append an approved reservation as 'Name | Car Number | Reservation Period | Approval Time'.

        Args:
            reservation_id: Unique reservation/request id (makes the call idempotent).
            name: Customer full name.
            car_number: Vehicle registration number.
            reservation_period: 'YYYY-MM-DD HH:MM - YYYY-MM-DD HH:MM'.
            approval_time: ISO 8601 timestamp of the administrator's approval.
        """
        try:
            entry = ReservationEntry(reservation_id, name, car_number, reservation_period, approval_time)
            result = storage.append(entry)
        except ValidationError as exc:
            raise ToolError(f"{VALIDATION_PREFIX} {exc}") from exc
        logger.info("Reservation %s: %s", reservation_id, result["status"])
        return RecordResult(**result)

    @server.tool()
    def reservation_status(reservation_id: str) -> StatusResult:
        """Check whether a reservation id has already been recorded."""
        return StatusResult(reservation_id=reservation_id, recorded=storage.is_recorded(reservation_id))

    @server.custom_route("/health", methods=["GET"])
    async def health(_: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "recorded_reservations": storage.count()})

    return server


class BearerAuthMiddleware:
    """ASGI middleware: bearer-token auth + sliding-window rate limit per client IP."""

    def __init__(
        self, app: ASGIApp, token: str, rate_limit_per_minute: int = 120, exempt_paths: tuple[str, ...] = ("/health",)
    ) -> None:
        self.app = app
        self._token = token.encode()
        self._limit = rate_limit_per_minute
        self._exempt = exempt_paths
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope["path"] in self._exempt:
            await self.app(scope, receive, send)
            return
        client = (scope.get("client") or ("unknown", 0))[0]
        if not self._allow(client):
            await self._reject(send, 429, "rate limit exceeded", {"retry-after": "60"})
            return
        headers = dict(scope.get("headers") or [])
        auth = headers.get(b"authorization", b"")
        scheme, _, provided = auth.partition(b" ")
        if scheme.lower() != b"bearer" or not hmac.compare_digest(provided.strip(), self._token):
            logger.warning("Rejected unauthenticated MCP request from %s", client)
            await self._reject(send, 401, "unauthorized", {"www-authenticate": 'Bearer realm="mcp"'})
            return
        await self.app(scope, receive, send)

    def _allow(self, client: str) -> bool:
        now = time.monotonic()
        with self._lock:
            hits = self._hits[client]
            while hits and now - hits[0] > 60:
                hits.popleft()
            if len(hits) >= self._limit:
                return False
            hits.append(now)
            return True

    @staticmethod
    async def _reject(send: Send, status: int, message: str, extra_headers: dict[str, str]) -> None:
        body = json.dumps({"error": message}).encode()
        headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
        headers += [(k.encode(), v.encode()) for k, v in extra_headers.items()]
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})


def create_http_app(settings: Settings, storage: ReservationFileStorage | None = None) -> ASGIApp:
    token = settings.mcp_auth_token
    if len(token) < MIN_TOKEN_LENGTH:
        raise RuntimeError(f"MCP_AUTH_TOKEN must be set to a secret of at least {MIN_TOKEN_LENGTH} characters.")
    storage = storage or ReservationFileStorage(settings.path("reservations_file"))
    server = build_mcp_server(storage)
    security = None
    if settings.mcp_allowed_hosts:
        security = TransportSecuritySettings(allowed_hosts=settings.mcp_allowed_hosts, allowed_origins=[])
    app = server.streamable_http_app(
        streamable_http_path="/mcp",
        stateless_http=True,
        json_response=True,
        transport_security=security,
        host=settings.mcp_host,
    )
    return BearerAuthMiddleware(app, token, settings.mcp_rate_limit_per_minute)


def main() -> None:
    import uvicorn

    settings = get_settings()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    uvicorn.run(create_http_app(settings), host=settings.mcp_host, port=settings.mcp_port, log_level="info")


if __name__ == "__main__":
    main()
