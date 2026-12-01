"""Load tests for each pipeline component plus an integrity check of the recorded data.

1. Chatbot in interactive dialogue mode - concurrent sessions asking questions.
2. Administrator confirmation - concurrent reservations escalated, then approved/rejected concurrently
   (resuming the interrupted LangGraph runs).
3. MCP server recording - concurrent ``record_reservation`` calls (in-process MCP or over HTTP),
   including duplicate submissions to verify idempotency.
"""

from __future__ import annotations

import json
import random
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path

from parking_bot.evaluation.rag_eval import latency_stats
from parking_bot.mcp_server.client import ReservationRecorder
from parking_bot.mcp_server.storage import ReservationEntry
from parking_bot.service import ParkingAssistant

QUESTIONS = [
    "What are your opening hours?",
    "How much does an EV space cost?",
    "Where is the car park?",
    "Can I cancel my reservation?",
    "Is there a car wash?",
    "How many free spaces are there now?",
    "What is the maximum vehicle height?",
    "Do you have bicycle racks?",
]
FIRST_NAMES = ["Anna", "John", "Maria", "Piotr", "Lena", "Tom", "Olga", "Max"]
LAST_NAMES = ["Smith", "Nowak", "Kowalski", "Brown", "Weber", "Rossi", "Novak", "Meyer"]


@dataclass
class ComponentResult:
    name: str
    operations: int
    errors: int
    duration_s: float
    latency: dict

    @property
    def throughput(self) -> float:
        return self.operations / self.duration_s if self.duration_s else 0.0


def _timed(fn, *args):
    started = time.perf_counter()
    try:
        result = fn(*args)
        return (time.perf_counter() - started) * 1000, result, None
    except Exception as exc:  # collected and reported as errors
        return (time.perf_counter() - started) * 1000, None, exc


def _run_parallel(fn, args_list: list[tuple], workers: int) -> tuple[list[float], list, list[Exception], float]:
    latencies, results, errors = [], [], []
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for future in as_completed([pool.submit(_timed, fn, *args) for args in args_list]):
            ms, result, error = future.result()
            latencies.append(ms)
            (errors if error else results).append(error or result)
    return latencies, results, errors, time.perf_counter() - started


def load_chatbot(assistant: ParkingAssistant, sessions: int, turns: int, workers: int) -> ComponentResult:
    def conversation(seed: int) -> list[float]:
        rnd = random.Random(seed)
        session_id, samples = None, []
        for _ in range(turns):
            started = time.perf_counter()
            session_id = assistant.chat(rnd.choice(QUESTIONS), session_id).session_id
            samples.append((time.perf_counter() - started) * 1000)
        return samples

    _, results, errors, duration = _run_parallel(conversation, [(i,) for i in range(sessions)], workers)
    per_turn = [ms for samples in results for ms in samples]
    return ComponentResult(
        "chatbot dialogue (per message)", sessions * turns, len(errors), duration, latency_stats(per_turn)
    )


def _reservation_dialogue(assistant: ParkingAssistant, index: int) -> str:
    start = (datetime.now() + timedelta(days=7 + index % 20)).replace(hour=8, minute=0, second=0, microsecond=0)
    plate = f"LT {index:05d}"
    script = [
        "I would like to book a parking space",
        f"{FIRST_NAMES[index % 8]} {LAST_NAMES[(index // 8) % 8]}",
        plate,
        f"{start:%Y-%m-%d %H:%M} to {start + timedelta(hours=9):%Y-%m-%d %H:%M}",
        "yes",
    ]
    session_id = None
    for message in script:
        result = assistant.chat(message, session_id)
        session_id = result.session_id
    if result.stage != "awaiting_admin" or not result.request_id:
        raise RuntimeError(f"reservation {index} not escalated: {result.replies[-1]}")
    return result.request_id


def load_admin(
    assistant: ParkingAssistant, reservations: int, workers: int
) -> tuple[ComponentResult, ComponentResult, dict]:
    lat, request_ids, errors, duration = _run_parallel(
        lambda i: _reservation_dialogue(assistant, i), [(i,) for i in range(reservations)], workers
    )
    escalation = ComponentResult(
        "reservation dialogue + escalation (5 turns)", reservations, len(errors), duration, latency_stats(lat)
    )
    decisions = [(rid, "approve" if i % 4 else "reject") for i, rid in enumerate(request_ids)]
    lat, results, errors, duration = _run_parallel(
        lambda rid, d: assistant.decide(rid, decision=d, comment="load test", admin="load-tester"), decisions, workers
    )
    approval = ComponentResult(
        "admin decision + resume + record", len(decisions), len(errors), duration, latency_stats(lat)
    )
    approved = [r for r in results if r.request.status == "approved"]
    integrity = {
        "approved": len(approved),
        "rejected": sum(r.request.status == "rejected" for r in results),
        "recorded_ok": sum(r.request.record_status == "recorded" for r in approved),
        "users_notified": sum(bool(r.user_messages) for r in results),
    }
    return escalation, approval, integrity


def load_mcp(recorder: ReservationRecorder, calls: int, workers: int) -> tuple[ComponentResult, dict]:
    run_id = uuid.uuid4().hex[:6].upper()
    entries = [
        ReservationEntry(
            reservation_id=f"LOAD-{run_id}-{i:05d}",
            name=f"{FIRST_NAMES[i % 8]} {LAST_NAMES[i % 8]}",
            car_number=f"MC {i:05d}",
            reservation_period="2027-01-10 08:00 - 2027-01-10 18:00",
            approval_time=datetime.now().astimezone().isoformat(),
        )
        for i in range(calls)
    ]
    duplicates = entries[: max(1, calls // 10)]
    args = [(e,) for e in entries + duplicates]
    lat, results, errors, duration = _run_parallel(recorder.record, args, workers)
    statuses = [r.get("status") for r in results]
    integrity = {
        "unique_entries": calls,
        "duplicate_submissions": len(duplicates),
        "recorded": statuses.count("recorded"),
        "detected_duplicates": statuses.count("duplicate"),
    }
    return ComponentResult("MCP record_reservation", len(args), len(errors), duration, latency_stats(lat)), integrity


def run_load_test(
    assistant: ParkingAssistant,
    recorder: ReservationRecorder,
    sessions: int = 20,
    turns: int = 5,
    reservations: int = 20,
    mcp_calls: int = 100,
    workers: int = 8,
) -> dict:
    chat = load_chatbot(assistant, sessions, turns, workers)
    escalation, approval, admin_integrity = load_admin(assistant, reservations, workers)
    mcp, mcp_integrity = load_mcp(recorder, mcp_calls, workers)
    components = [chat, escalation, approval, mcp]
    return {
        "parameters": {
            "sessions": sessions,
            "turns": turns,
            "reservations": reservations,
            "mcp_calls": mcp_calls,
            "workers": workers,
            "llm_provider": assistant.settings.resolved_llm_provider(),
            "recorder": type(recorder).__name__,
        },
        "components": [
            {**c.__dict__, "throughput_per_s": round(c.throughput, 2), "duration_s": round(c.duration_s, 3)}
            for c in components
        ],
        "integrity": {"admin_flow": admin_integrity, "mcp": mcp_integrity},
    }


def write_load_report(result: dict, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Load Test Report",
        "",
        f"Generated: {datetime.now():%Y-%m-%d %H:%M}",
        "",
        "## Parameters",
        *[f"- **{k}**: {v}" for k, v in result["parameters"].items()],
        "",
        "## Components",
        "",
        "| Component | Ops | Errors | Throughput (ops/s) | Mean (ms) | p50 (ms) | p95 (ms) | Max (ms) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for c in result["components"]:
        lat = c["latency"]
        lines.append(
            f"| {c['name']} | {c['operations']} | {c['errors']} | {c['throughput_per_s']} | {lat['mean_ms']} | "
            f"{lat['p50_ms']} | {lat['p95_ms']} | {lat['max_ms']} |"
        )
    lines += ["", "## Integrity checks", "", "```json", json.dumps(result["integrity"], indent=2), "```", ""]
    path = output_dir / "load_test_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    (output_dir / "load_test_report.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return path
