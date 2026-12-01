"""Clients used by the orchestrator to record approved reservations.

* :class:`McpRecorder` - talks MCP to the reservation server, either over authenticated Streamable HTTP
  (production) or in-process (single-process demo / tests). Retries transient failures.
* :class:`LocalFileRecorder` - plain function-call fallback (as allowed by the specification when an
  MCP server is not available).
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Protocol

import anyio
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.server.mcpserver import MCPServer
from mcp.shared._httpx_utils import create_mcp_http_client

from parking_bot.config import Settings
from parking_bot.mcp_server.server import TOOL_NAME, VALIDATION_PREFIX, build_mcp_server
from parking_bot.mcp_server.storage import ReservationEntry, ReservationFileStorage, ValidationError

logger = logging.getLogger(__name__)


class RecorderError(RuntimeError):
    pass


class RecorderValidationError(RecorderError):
    """The reservation data was rejected by the server - retrying will not help."""


class ReservationRecorder(Protocol):
    def record(self, entry: ReservationEntry) -> dict: ...


def _root_cause(exc: BaseException) -> BaseException:
    """Unwrap anyio/asyncio exception groups so logs show the real transport error (e.g. HTTP 429)."""
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return exc


def run_sync(async_fn, *args: Any) -> Any:
    """Run an async function from sync code, also when called from a thread that has a running loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return anyio.run(async_fn, *args)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(anyio.run, async_fn, *args).result()


class LocalFileRecorder:
    def __init__(self, storage: ReservationFileStorage) -> None:
        self.storage = storage

    def record(self, entry: ReservationEntry) -> dict:
        try:
            return self.storage.append(entry)
        except ValidationError as exc:
            raise RecorderValidationError(str(exc)) from exc


class McpRecorder:
    def __init__(
        self,
        target: str | MCPServer,
        token: str | None = None,
        timeout_seconds: float = 15.0,
        attempts: int = 3,
    ) -> None:
        self.target = target
        self.token = token
        self.timeout_seconds = timeout_seconds
        self.attempts = attempts

    def _client(self) -> Client:
        if isinstance(self.target, str):
            headers = {"Authorization": f"Bearer {self.token}"} if self.token else None
            transport = streamable_http_client(self.target, http_client=create_mcp_http_client(headers=headers))
            return Client(transport, read_timeout_seconds=self.timeout_seconds)
        return Client(self.target, read_timeout_seconds=self.timeout_seconds)

    async def acall(self, tool: str, arguments: dict) -> dict:
        with anyio.fail_after(self.timeout_seconds):
            async with self._client() as client:
                result = await client.call_tool(tool, arguments)
        text = "\n".join(getattr(block, "text", "") for block in result.content)
        if result.is_error:
            if VALIDATION_PREFIX in text:
                raise RecorderValidationError(text)
            raise RecorderError(text or "MCP tool call failed")
        data = result.structured_content
        if isinstance(data, dict) and set(data) == {"result"} and isinstance(data["result"], dict):
            data = data["result"]
        if not data and text:
            data = json.loads(text)
        return data or {}

    def record(self, entry: ReservationEntry) -> dict:
        arguments = {
            "reservation_id": entry.reservation_id,
            "name": entry.name,
            "car_number": entry.car_number,
            "reservation_period": entry.reservation_period,
            "approval_time": entry.approval_time,
        }
        last_error: Exception | None = None
        for attempt in range(1, self.attempts + 1):
            try:
                return run_sync(self.acall, TOOL_NAME, arguments)
            except RecorderValidationError:
                raise
            except Exception as exc:  # transport/server errors: retry with backoff (idempotent by reservation id)
                last_error = _root_cause(exc)
            logger.warning("MCP record attempt %d/%d failed: %s", attempt, self.attempts, last_error)
            if attempt < self.attempts:
                time.sleep(0.2 * 2**attempt)
        raise RecorderError(f"Could not record reservation via MCP: {last_error}") from last_error


def build_recorder(settings: Settings) -> ReservationRecorder:
    mode = settings.recorder
    if mode == "auto":
        mode = "mcp-http" if settings.mcp_server_url else "mcp-inprocess"
    storage = ReservationFileStorage(settings.path("reservations_file"))
    if mode == "local":
        return LocalFileRecorder(storage)
    if mode == "mcp-http":
        if not settings.mcp_server_url:
            raise RuntimeError("RECORDER=mcp-http requires MCP_SERVER_URL")
        return McpRecorder(settings.mcp_server_url, settings.mcp_auth_token)
    return McpRecorder(build_mcp_server(storage))
