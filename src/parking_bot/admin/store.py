"""Persistent store of reservation approval requests (SQLite)."""

from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

RequestStatus = Literal["pending", "approved", "rejected"]
RecordStatus = Literal["not_applicable", "pending", "recorded", "failed"]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS approval_requests (
    request_id TEXT PRIMARY KEY,
    thread_id TEXT NOT NULL,
    reservation TEXT NOT NULL,
    message TEXT NOT NULL,
    status TEXT NOT NULL,
    admin_comment TEXT,
    decided_by TEXT,
    created_at TEXT NOT NULL,
    decided_at TEXT,
    record_status TEXT NOT NULL DEFAULT 'not_applicable',
    record_info TEXT
);
CREATE INDEX IF NOT EXISTS idx_requests_status ON approval_requests(status, created_at);
"""


def utcnow() -> datetime:
    return datetime.now(UTC)


class ApprovalRequest(BaseModel):
    request_id: str
    thread_id: str
    reservation: dict
    message: str
    status: RequestStatus = "pending"
    admin_comment: str | None = None
    decided_by: str | None = None
    created_at: datetime = Field(default_factory=utcnow)
    decided_at: datetime | None = None
    record_status: RecordStatus = "not_applicable"
    record_info: dict | None = None


class AdminRequestStore:
    def __init__(self, path: Path | str = ":memory:") -> None:
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def create(self, request: ApprovalRequest) -> ApprovalRequest:
        with self._lock:
            self._conn.execute(
                "INSERT INTO approval_requests VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    request.request_id,
                    request.thread_id,
                    json.dumps(request.reservation, default=str),
                    request.message,
                    request.status,
                    request.admin_comment,
                    request.decided_by,
                    request.created_at.isoformat(),
                    request.decided_at.isoformat() if request.decided_at else None,
                    request.record_status,
                    json.dumps(request.record_info) if request.record_info else None,
                ),
            )
            self._conn.commit()
        return request

    def get(self, request_id: str) -> ApprovalRequest | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM approval_requests WHERE request_id = ?", (request_id,)).fetchone()
        return self._to_model(row) if row else None

    def list(self, status: RequestStatus | None = None, limit: int = 100) -> list[ApprovalRequest]:
        query, params = "SELECT * FROM approval_requests", []
        if status:
            query, params = query + " WHERE status = ?", [status]
        with self._lock:
            rows = self._conn.execute(query + " ORDER BY created_at DESC LIMIT ?", [*params, limit]).fetchall()
        return [self._to_model(r) for r in rows]

    def decide(self, request_id: str, approved: bool, comment: str | None, decided_by: str) -> ApprovalRequest | None:
        """Atomically move a *pending* request to approved/rejected. Returns ``None`` if it was not pending."""
        with self._lock:
            cursor = self._conn.execute(
                "UPDATE approval_requests SET status = ?, admin_comment = ?, decided_by = ?, decided_at = ?, "
                "record_status = ? WHERE request_id = ? AND status = 'pending'",
                (
                    "approved" if approved else "rejected",
                    comment,
                    decided_by,
                    utcnow().isoformat(),
                    "pending" if approved else "not_applicable",
                    request_id,
                ),
            )
            self._conn.commit()
            changed = cursor.rowcount == 1
        return self.get(request_id) if changed else None

    def set_record_status(self, request_id: str, status: RecordStatus, info: dict | None = None) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE approval_requests SET record_status = ?, record_info = ? WHERE request_id = ?",
                (status, json.dumps(info, default=str) if info else None, request_id),
            )
            self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    @staticmethod
    def _to_model(row: sqlite3.Row) -> ApprovalRequest:
        data = dict(row)
        data["reservation"] = json.loads(data["reservation"])
        data["record_info"] = json.loads(data["record_info"]) if data["record_info"] else None
        return ApprovalRequest(**data)
