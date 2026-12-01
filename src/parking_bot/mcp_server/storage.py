"""Append-only, validated, idempotent storage of confirmed reservations.

File entry format (one reservation per line)::

    Name | Car Number | Reservation Period | Approval Time

The file path is fixed by server configuration - clients can never choose where data is written.
Writes are serialised with a cross-process file lock and flushed with ``fsync``.
"""

from __future__ import annotations

import os
import re
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

HEADER = "# Name | Car Number | Reservation Period | Approval Time\n"
_NAME_RE = re.compile(r"^[^\W\d_](?:[^\W\d_]|['\- ]){0,99}$")
_PLATE_RE = re.compile(r"^[A-Z0-9][A-Z0-9 -]{1,10}[A-Z0-9]$")
_PERIOD_RE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}) - (\d{4}-\d{2}-\d{2} \d{2}:\d{2})$")
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")


class ValidationError(ValueError):
    pass


@dataclass(frozen=True)
class ReservationEntry:
    reservation_id: str
    name: str
    car_number: str
    reservation_period: str
    approval_time: str

    def validated(self) -> ReservationEntry:
        name = " ".join(self.name.split())
        car = " ".join(self.car_number.upper().split())
        period = " ".join(self.reservation_period.split())
        if not _ID_RE.match(self.reservation_id):
            raise ValidationError("reservation_id must be 4-64 characters [A-Za-z0-9_-].")
        if not _NAME_RE.match(name):
            raise ValidationError("name may contain only letters, spaces, hyphens and apostrophes (max 100).")
        if not _PLATE_RE.match(car):
            raise ValidationError("car_number must be 3-12 characters [A-Z0-9 -].")
        match = _PERIOD_RE.match(period)
        if not match:
            raise ValidationError("reservation_period must look like 'YYYY-MM-DD HH:MM - YYYY-MM-DD HH:MM'.")
        start, end = (datetime.strptime(g, "%Y-%m-%d %H:%M") for g in match.groups())
        if end <= start:
            raise ValidationError("reservation_period end must be after its start.")
        try:
            approved = datetime.fromisoformat(self.approval_time.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValidationError("approval_time must be an ISO 8601 timestamp.") from exc
        if approved.tzinfo is None:
            approved = approved.astimezone()
        approval = approved.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%S UTC")
        return ReservationEntry(self.reservation_id, name, car, period, approval)

    def to_line(self) -> str:
        return f"{self.name} | {self.car_number} | {self.reservation_period} | {self.approval_time}\n"


@contextmanager
def _exclusive_lock(lock_path: Path) -> Iterator[None]:
    with open(lock_path, "a+b") as handle:
        if os.name == "nt":
            import msvcrt

            while True:
                try:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError:
                    time.sleep(0.01)
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)


class ReservationFileStorage:
    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._index_path = self.path.with_suffix(self.path.suffix + ".index")
        self._lock_path = self.path.with_suffix(self.path.suffix + ".lock")
        self._thread_lock = threading.Lock()

    def _recorded_ids(self) -> set[str]:
        if not self._index_path.exists():
            return set()
        return set(self._index_path.read_text(encoding="utf-8").split())

    def is_recorded(self, reservation_id: str) -> bool:
        return reservation_id in self._recorded_ids()

    def append(self, entry: ReservationEntry) -> dict:
        entry = entry.validated()
        with self._thread_lock, _exclusive_lock(self._lock_path):
            if entry.reservation_id in self._recorded_ids():
                return {"status": "duplicate", "reservation_id": entry.reservation_id}
            new_file = not self.path.exists() or self.path.stat().st_size == 0
            with open(self.path, "a", encoding="utf-8", newline="\n") as fh:
                if new_file:
                    fh.write(HEADER)
                fh.write(entry.to_line())
                fh.flush()
                os.fsync(fh.fileno())
            with open(self._index_path, "a", encoding="utf-8", newline="\n") as fh:
                fh.write(entry.reservation_id + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        return {"status": "recorded", "reservation_id": entry.reservation_id, "entry": entry.to_line().strip()}

    def count(self) -> int:
        if not self.path.exists():
            return 0
        with open(self.path, encoding="utf-8") as fh:
            return sum(1 for line in fh if line.strip() and not line.startswith("#"))
