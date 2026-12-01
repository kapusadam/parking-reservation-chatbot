from datetime import datetime, timedelta

import pytest

from parking_bot.admin import AdminAgent, AdminDecision, AdminRequestStore, AmbiguousDecisionError, WebhookNotifier
from parking_bot.reservation import ReservationDetails


def _details(start_in_hours=48, hours=8):
    start = datetime.now() + timedelta(hours=start_in_hours)
    return ReservationDetails(
        first_name="Anna", last_name="Nowak", car_number="KR 777XY", start=start, end=start + timedelta(hours=hours)
    )


def test_submit_stores_request_and_decision_is_atomic():
    agent = AdminAgent(AdminRequestStore())
    request = agent.submit("thread-1", _details(), {"free": 10, "total": 40})
    assert request.request_id.startswith("RSV-") and "Anna Nowak" in request.message
    assert agent.store.list("pending")[0].request_id == request.request_id
    decided = agent.store.decide(request.request_id, True, "ok", "admin-1")
    assert decided.status == "approved" and decided.record_status == "pending"
    assert agent.store.decide(request.request_id, False, "late", "admin-2") is None  # cannot be decided twice


def test_request_flags_unusual_reservations():
    flags = AdminAgent.flags(_details(start_in_hours=1, hours=24 * 8), free_spaces=1)
    assert any("short notice" in f for f in flags)
    assert any("long stay" in f for f in flags)
    assert any("low availability" in f for f in flags)


@pytest.mark.parametrize(
    ("decision", "comment", "approved"),
    [
        ("approve", None, True),
        ("reject", "maintenance on that day", False),
        (None, "Looks fine, go ahead", True),
        (None, "Rejected - level P1 is closed", False),
    ],
)
def test_interpret_admin_reply(decision, comment, approved):
    result = AdminAgent(AdminRequestStore()).interpret(decision, comment, "admin")
    assert result.approved is approved


@pytest.mark.parametrize(("decision", "comment"), [(None, "hmm, let me think"), (None, ""), ("maybe", None)])
def test_ambiguous_admin_reply_raises(decision, comment):
    with pytest.raises(AmbiguousDecisionError):
        AdminAgent(AdminRequestStore()).interpret(decision, comment)


def test_webhook_notifier_posts_and_tolerates_failures(monkeypatch):
    import httpx

    calls = []
    monkeypatch.setattr(httpx, "post", lambda url, json, timeout: calls.append((url, json)))
    agent = AdminAgent(AdminRequestStore(), notifier=WebhookNotifier("https://hooks.example/admin"))
    request = agent.submit("thread-1", _details(), {"free": 5, "total": 40})
    assert calls == [("https://hooks.example/admin", {"text": request.message, "request_id": request.request_id})]

    def boom(*args, **kwargs):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(httpx, "post", boom)
    assert agent.submit("thread-2", _details(), {"free": 5, "total": 40}).status == "pending"


def test_user_messages_for_each_outcome():
    details = _details()
    approved = AdminDecision(approved=True)
    assert "approved and confirmed" in AdminAgent.user_message(details, "RSV-1", approved, {"status": "recorded"})
    assert "declined" in AdminAgent.user_message(details, "RSV-1", AdminDecision(approved=False, reason="full"), None)
    assert "Reason: full. You are welcome" in AdminAgent.user_message(
        details, "RSV-1", AdminDecision(approved=False, reason="full"), None
    )
    assert "booked in the meantime" in AdminAgent.user_message(details, "RSV-1", approved, {"status": "no_space"})
    assert "staff has been notified" in AdminAgent.user_message(details, "RSV-1", approved, {"status": "failed"})
