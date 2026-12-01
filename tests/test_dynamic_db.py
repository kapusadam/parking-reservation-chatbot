from datetime import datetime, timedelta

from parking_bot.dynamic_db import ParkingDatabase


def _period(days=20):
    start = (datetime.now() + timedelta(days=days)).replace(hour=8, minute=0, second=0, microsecond=0)
    return start, start + timedelta(hours=10)


def test_booking_reduces_availability_and_is_idempotent():
    db = ParkingDatabase()
    start, end = _period()
    before = db.availability(start, end, "ev")["ev"]["free"]
    space = db.book("ev", start, end, booking_id="RSV-1")
    assert space is not None
    assert db.book("ev", start, end, booking_id="RSV-1") == space  # same booking id -> same space, no double booking
    assert db.availability(start, end, "ev")["ev"]["free"] == before - 1
    # a non-overlapping period is unaffected
    assert db.availability(end + timedelta(hours=1), end + timedelta(hours=2), "ev")["ev"]["free"] == before


def test_book_returns_none_when_full():
    db = ParkingDatabase()
    start, end = _period()
    total = db.availability(start, end, "accessible")["accessible"]["total"]
    assert all(db.book("accessible", start, end) for _ in range(total))
    assert db.book("accessible", start, end) is None


def test_seeded_occupancy_and_descriptions():
    db = ParkingDatabase()
    now = db.current_availability()
    assert now["standard"] == {"total": 40, "free": 12}
    assert "ev: 4.00 EUR/hour" in db.describe_prices()
    assert "Sunday: 08:00-22:00" in db.describe_hours()
