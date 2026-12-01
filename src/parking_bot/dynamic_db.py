"""Dynamic parking data stored in SQL (SQLite): working hours, prices, spaces and bookings.

Static, rarely changing knowledge lives in the vector database; values that change often
(availability, prices, opening hours) are queried from here at answer time so they are never stale.
"""

from __future__ import annotations

import sqlite3
import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

SPACE_TYPES = ("standard", "ev", "accessible", "motorcycle")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS working_hours (
    day TEXT PRIMARY KEY, position INTEGER NOT NULL, open_time TEXT NOT NULL, close_time TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS prices (
    space_type TEXT PRIMARY KEY, hourly REAL NOT NULL, daily REAL NOT NULL, monthly REAL NOT NULL,
    currency TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS spaces (
    space_id TEXT PRIMARY KEY, space_type TEXT NOT NULL, level TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS bookings (
    booking_id TEXT PRIMARY KEY, space_id TEXT NOT NULL REFERENCES spaces(space_id),
    start_ts TEXT NOT NULL, end_ts TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'confirmed'
);
CREATE INDEX IF NOT EXISTS idx_bookings_space ON bookings(space_id, start_ts, end_ts);
"""

_HOURS = [
    ("Monday", "06:00", "23:00"),
    ("Tuesday", "06:00", "23:00"),
    ("Wednesday", "06:00", "23:00"),
    ("Thursday", "06:00", "23:00"),
    ("Friday", "06:00", "23:59"),
    ("Saturday", "07:00", "23:59"),
    ("Sunday", "08:00", "22:00"),
]
_PRICES = [
    ("standard", 3.0, 25.0, 180.0, "EUR"),
    ("ev", 4.0, 30.0, 220.0, "EUR"),
    ("accessible", 1.5, 12.0, 90.0, "EUR"),
    ("motorcycle", 1.0, 8.0, 60.0, "EUR"),
]
_SPACES = {
    "standard": (40, "S", "P1"),
    "ev": (8, "E", "P0"),
    "accessible": (4, "A", "P0"),
    "motorcycle": (6, "M", "P-1"),
}


@dataclass(frozen=True)
class Price:
    space_type: str
    hourly: float
    daily: float
    monthly: float
    currency: str


class ParkingDatabase:
    def __init__(self, path: Path | str = ":memory:") -> None:
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        with self._tx() as cur:
            cur.executescript(_SCHEMA)
        if not self._has_data():
            self.seed()

    @contextmanager
    def _tx(self) -> Iterator[sqlite3.Cursor]:
        with self._lock:
            cur = self._conn.cursor()
            try:
                yield cur
                self._conn.commit()
            except Exception:
                self._conn.rollback()
                raise
            finally:
                cur.close()

    def _has_data(self) -> bool:
        with self._tx() as cur:
            return cur.execute("SELECT COUNT(*) FROM spaces").fetchone()[0] > 0

    def seed(self, now: datetime | None = None) -> None:
        """Insert demo data, including some current occupancy so availability is realistic."""
        now = now or datetime.now()
        with self._tx() as cur:
            cur.executemany(
                "INSERT OR REPLACE INTO working_hours VALUES (?, ?, ?, ?)",
                [(d, i, o, c) for i, (d, o, c) in enumerate(_HOURS)],
            )
            cur.executemany("INSERT OR REPLACE INTO prices VALUES (?, ?, ?, ?, ?)", _PRICES)
            for space_type, (count, prefix, level) in _SPACES.items():
                cur.executemany(
                    "INSERT OR IGNORE INTO spaces VALUES (?, ?, ?)",
                    [(f"{prefix}{i:03d}", space_type, level) for i in range(1, count + 1)],
                )
            start = now.replace(hour=0, minute=0, second=0, microsecond=0)
            occupied = [f"S{i:03d}" for i in range(1, 29)] + [f"E{i:03d}" for i in range(1, 6)] + ["A001"]
            cur.executemany(
                "INSERT INTO bookings VALUES (?, ?, ?, ?, 'confirmed')",
                [(f"seed-{sid}", sid, start.isoformat(), (start + timedelta(days=3)).isoformat()) for sid in occupied],
            )

    def close(self) -> None:
        self._conn.close()

    # --- queries ---------------------------------------------------------------------------
    def working_hours(self) -> list[tuple[str, str, str]]:
        with self._tx() as cur:
            rows = cur.execute("SELECT day, open_time, close_time FROM working_hours ORDER BY position").fetchall()
        return [(r["day"], r["open_time"], r["close_time"]) for r in rows]

    def prices(self) -> list[Price]:
        with self._tx() as cur:
            rows = cur.execute("SELECT * FROM prices ORDER BY hourly DESC").fetchall()
        return [Price(**dict(r)) for r in rows]

    def availability(self, start: datetime, end: datetime, space_type: str | None = None) -> dict[str, dict[str, int]]:
        """Return ``{space_type: {"total": n, "free": m}}`` for the given period."""
        query = """
            SELECT s.space_type, COUNT(*) AS total,
                   SUM(CASE WHEN EXISTS (
                        SELECT 1 FROM bookings b WHERE b.space_id = s.space_id AND b.status = 'confirmed'
                          AND b.start_ts < ? AND b.end_ts > ?) THEN 0 ELSE 1 END) AS free
            FROM spaces s {where} GROUP BY s.space_type ORDER BY s.space_type
        """
        params: list[str] = [end.isoformat(), start.isoformat()]
        where = ""
        if space_type:
            where, params = "WHERE s.space_type = ?", [*params, space_type]
        with self._tx() as cur:
            rows = cur.execute(query.format(where=where), params).fetchall()
        return {r["space_type"]: {"total": r["total"], "free": r["free"]} for r in rows}

    def current_availability(self) -> dict[str, dict[str, int]]:
        now = datetime.now()
        return self.availability(now, now + timedelta(minutes=1))

    def book(self, space_type: str, start: datetime, end: datetime, booking_id: str | None = None) -> str | None:
        """Assign the first free space of ``space_type``; returns the space id or ``None`` if full."""
        booking_id = booking_id or uuid.uuid4().hex
        with self._tx() as cur:
            existing = cur.execute("SELECT space_id FROM bookings WHERE booking_id = ?", (booking_id,)).fetchone()
            if existing:
                return existing["space_id"]
            row = cur.execute(
                """
                SELECT s.space_id FROM spaces s WHERE s.space_type = ? AND NOT EXISTS (
                    SELECT 1 FROM bookings b WHERE b.space_id = s.space_id AND b.status = 'confirmed'
                      AND b.start_ts < ? AND b.end_ts > ?)
                ORDER BY s.space_id LIMIT 1
                """,
                (space_type, end.isoformat(), start.isoformat()),
            ).fetchone()
            if row is None:
                return None
            cur.execute(
                "INSERT INTO bookings VALUES (?, ?, ?, ?, 'confirmed')",
                (booking_id, row["space_id"], start.isoformat(), end.isoformat()),
            )
            return row["space_id"]

    # --- formatting helpers used as LLM context ---------------------------------------------
    def describe_hours(self) -> str:
        lines = [f"- {day}: {o}-{c}" for day, o, c in self.working_hours()]
        return "Opening hours:\n" + "\n".join(lines)

    def describe_prices(self) -> str:
        lines = [
            f"- {p.space_type}: {p.hourly:.2f} {p.currency}/hour, {p.daily:.2f} {p.currency}/day, "
            f"{p.monthly:.2f} {p.currency}/month"
            for p in self.prices()
        ]
        return "Current prices:\n" + "\n".join(lines)

    def describe_availability(self, start: datetime | None = None, end: datetime | None = None) -> str:
        if start and end:
            data, label = self.availability(start, end), f"from {start:%Y-%m-%d %H:%M} to {end:%Y-%m-%d %H:%M}"
        else:
            data, label = self.current_availability(), "right now"
        lines = [f"- {t}: {v['free']} free of {v['total']}" for t, v in data.items()]
        return f"Space availability {label}:\n" + "\n".join(lines)

    def snapshot(self) -> str:
        return "\n\n".join([self.describe_hours(), self.describe_prices(), self.describe_availability()])
