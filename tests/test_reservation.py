from datetime import datetime, timedelta

import pytest

from parking_bot.reservation import ReservationDetails, parse_period, rule_based_extract, validate

NOW = datetime(2026, 11, 30, 12, 0)


@pytest.mark.parametrize(
    ("text", "start", "end"),
    [
        ("2026-12-01 08:00 to 2026-12-02 18:30", datetime(2026, 12, 1, 8), datetime(2026, 12, 2, 18, 30)),
        ("on 2026-12-01 from 08:00 to 18:00", datetime(2026, 12, 1, 8), datetime(2026, 12, 1, 18)),
        ("05.12.2026 22:00 - 06:00", datetime(2026, 12, 5, 22), datetime(2026, 12, 6, 6)),
        ("tomorrow 9:00 until 17:00", datetime(2026, 12, 1, 9), datetime(2026, 12, 1, 17)),
    ],
)
def test_parse_period_formats(text, start, end):
    assert parse_period(text, NOW) == (start, end)


def test_rule_based_extraction_uses_the_awaited_slot():
    assert rule_based_extract("Jan Kowalski", "first_name", NOW).last_name == "Kowalski"
    assert rule_based_extract("wx 1234a", "car_number", NOW).car_number == "WX 1234A"
    end_only = rule_based_extract("18:00", "end", NOW, default_date=datetime(2026, 12, 3, 9))
    assert end_only.end == datetime(2026, 12, 3, 18) and end_only.start is None


def test_rule_based_extraction_from_full_sentence_without_false_names():
    result = rule_based_extract(
        "My name is Anna Nowak, plate number KR 777XY, EV spot 2026-12-02 10:00 to 2026-12-02 14:00", None, NOW
    )
    assert (result.first_name, result.last_name, result.car_number) == ("Anna", "Nowak", "KR 777XY")
    assert result.space_type == "ev" and result.end == datetime(2026, 12, 2, 14)
    assert rule_based_extract("I'm looking for parking near the station", None, NOW).first_name is None


def test_validation_rules():
    ok = ReservationDetails(
        first_name="Anna",
        last_name="O'Neil-Smith",
        car_number="WX 1234A",
        start=NOW + timedelta(days=1),
        end=NOW + timedelta(days=1, hours=5),
    )
    assert validate(ok, NOW) == {}
    bad = ok.model_copy(update={"car_number": "X|Y", "start": NOW - timedelta(days=1), "end": NOW - timedelta(days=2)})
    assert set(validate(bad, NOW)) == {"car_number", "start", "end"}
    too_long = ok.model_copy(update={"end": ok.start + timedelta(days=31)})
    assert "end" in validate(too_long, NOW)


def test_details_summary_and_missing_fields():
    details = ReservationDetails(first_name="Anna", car_number="AB 123")
    assert details.missing_fields() == ["last_name", "start", "end"]
    details = details.model_copy(update={"last_name": "Nowak", "start": NOW, "end": NOW + timedelta(hours=2)})
    assert details.is_complete and details.period == "2026-11-30 12:00 - 2026-11-30 14:00"
