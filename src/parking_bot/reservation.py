"""Reservation details: data model, validation and extraction from free-text user messages."""

from __future__ import annotations

import logging
import re
from datetime import datetime, timedelta

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from parking_bot.dynamic_db import SPACE_TYPES
from parking_bot.llm import structured_output

logger = logging.getLogger(__name__)

REQUIRED_FIELDS = ("first_name", "last_name", "car_number", "start", "end")
MAX_RESERVATION = timedelta(days=30)
_NAME_RE = re.compile(r"^(?:[^\W\d_]|['\- ]){1,50}$")
_PLATE_RE = re.compile(r"^[A-Z0-9][A-Z0-9 -]{1,10}[A-Z0-9]$")
_DATE_FORMATS = ("%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M", "%Y-%m-%d %H.%M", "%d.%m.%Y %H:%M", "%d/%m/%Y %H:%M")

FIELD_PROMPTS = {
    "first_name": "What is your first name and surname?",
    "last_name": "What is your surname?",
    "car_number": "What is your car's registration (plate) number?",
    "start": "For which period would you like to reserve? Please give a start and end, e.g. "
    "'2026-12-01 08:00 to 2026-12-01 18:00'.",
    "end": "Until when do you need the space? (e.g. '2026-12-01 18:00')",
}


class ReservationDetails(BaseModel):
    first_name: str | None = None
    last_name: str | None = None
    car_number: str | None = None
    start: datetime | None = None
    end: datetime | None = None
    space_type: str = "standard"

    def missing_fields(self) -> list[str]:
        return [f for f in REQUIRED_FIELDS if getattr(self, f) in (None, "")]

    @property
    def is_complete(self) -> bool:
        return not self.missing_fields()

    @property
    def full_name(self) -> str:
        return " ".join(p for p in (self.first_name, self.last_name) if p)

    @property
    def period(self) -> str:
        if not (self.start and self.end):
            return ""
        return f"{self.start:%Y-%m-%d %H:%M} - {self.end:%Y-%m-%d %H:%M}"

    def summary(self) -> str:
        return (
            f"- Name: {self.full_name}\n- Car number: {self.car_number}\n- Period: {self.period}\n"
            f"- Space type: {self.space_type}"
        )

    def merge(self, other: ReservationExtraction) -> ReservationDetails:
        data = self.model_dump()
        for key, value in other.model_dump().items():
            if value not in (None, ""):
                data[key] = value
        return ReservationDetails(**data)


class ReservationExtraction(BaseModel):
    """Reservation fields mentioned in the user's latest message (all optional)."""

    first_name: str | None = Field(None, description="Customer first name")
    last_name: str | None = Field(None, description="Customer surname / last name")
    car_number: str | None = Field(None, description="Vehicle registration / licence plate number")
    start: datetime | None = Field(None, description="Reservation start, ISO 8601 local time")
    end: datetime | None = Field(None, description="Reservation end, ISO 8601 local time")
    space_type: str | None = Field(None, description=f"One of: {', '.join(SPACE_TYPES)}")


def normalize_plate(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().upper())


def validate(details: ReservationDetails, now: datetime | None = None) -> dict[str, str]:
    """Return ``{field: error message}`` for invalid values (missing values are not errors)."""
    now = now or datetime.now()
    errors: dict[str, str] = {}
    for name_field in ("first_name", "last_name"):
        value = getattr(details, name_field)
        if value and not _NAME_RE.match(value):
            errors[name_field] = "Names may only contain letters, spaces, hyphens and apostrophes."
    if details.car_number and not _PLATE_RE.match(details.car_number):
        errors["car_number"] = "The car number should be 3-12 letters/digits (spaces or hyphens allowed)."
    if details.start and details.start < now - timedelta(minutes=5):
        errors["start"] = "The reservation must start in the future."
    if details.start and details.end:
        if details.end <= details.start:
            errors["end"] = "The end of the reservation must be after its start."
        elif details.end - details.start > MAX_RESERVATION:
            errors["end"] = "Reservations can last at most 30 days (use a monthly pass for longer stays)."
    if details.space_type not in SPACE_TYPES:
        errors["space_type"] = f"Space type must be one of: {', '.join(SPACE_TYPES)}."
    return errors


def clear_invalid(details: ReservationDetails, errors: dict[str, str]) -> ReservationDetails:
    data = details.model_dump()
    for key in errors:
        data[key] = "standard" if key == "space_type" else None
    return ReservationDetails(**data)


# --- extraction ------------------------------------------------------------------------------
_EXTRACT_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You extract parking reservation details from the user's latest message. Current local time: "
            "{now}. Convert relative dates (today, tomorrow, next Monday) to absolute ISO 8601 datetimes. "
            "Only fill fields that are explicitly stated; leave others null. The assistant is currently asking "
            "for: {awaiting}. If the message is just a bare value, assign it to that field. Car numbers must be "
            "upper-case. Space type must be one of: {space_types}.",
        ),
        ("human", "{message}"),
    ]
)


class ReservationExtractor:
    def __init__(self, llm: BaseChatModel | None = None) -> None:
        self._chain = None
        model = structured_output(llm, ReservationExtraction)
        if model is not None:
            self._chain = _EXTRACT_PROMPT | model

    def extract(
        self, message: str, awaiting: str | None, now: datetime | None = None, default_date: datetime | None = None
    ) -> ReservationExtraction:
        now = now or datetime.now()
        if self._chain is not None:
            try:
                result = self._chain.invoke(
                    {
                        "message": message,
                        "awaiting": awaiting or "any field",
                        "now": now.strftime("%A %Y-%m-%d %H:%M"),
                        "space_types": ", ".join(SPACE_TYPES),
                    }
                )
                if isinstance(result, ReservationExtraction):
                    if result.car_number:
                        result.car_number = normalize_plate(result.car_number)
                    return result
            except Exception as exc:
                logger.warning("LLM extraction failed, using rule-based extraction: %s", exc)
        return rule_based_extract(message, awaiting, now, default_date)


_NAME_WORD = r"([^\W\d_][\w'-]*)"
_NAME_INTRO_STRONG = re.compile(rf"(?i)\b(?:my name is|name is|name:)\s+{_NAME_WORD}(?:\s+{_NAME_WORD})?")
_NAME_INTRO_WEAK = re.compile(rf"(?i)\b(?:i am|i'm|this is|it's)\s+{_NAME_WORD}(?:\s+{_NAME_WORD})?")
_PLATE_INTRO = re.compile(
    r"(?i)\b(?:car number|plate(?: number)?|registration(?: number)?|reg(?:istration)?\.?|licen[cs]e plate)"
    r"\s*(?:is|:)?\s*([A-Za-z0-9][A-Za-z0-9 -]{1,10}[A-Za-z0-9])"
)
_DATE_OR_TIME = re.compile(
    r"(?P<date>\b\d{4}-\d{2}-\d{2}(?!\d)|\b\d{2}[./]\d{2}[./]\d{4}(?!\d)|\btoday\b|\btomorrow\b)"
    r"|(?P<time>(?<![\d.:])\d{1,2}[:.]\d{2}(?![\d.:]))",
    re.IGNORECASE,
)
_SPACE_WORDS = {
    "ev": ("ev ", "electric", "charging", "charger"),
    "accessible": ("accessible", "disabled", "wheelchair", "handicap"),
    "motorcycle": ("motorcycle", "motorbike", "scooter"),
}
_STOP_WORDS = {
    "yes",
    "no",
    "ok",
    "okay",
    "hi",
    "hello",
    "thanks",
    "thank",
    "please",
    "cancel",
    "stop",
    "reserve",
    "book",
}


def _parse_date(token: str | None, now: datetime) -> datetime | None:
    if not token:
        return None
    lowered = token.lower()
    if lowered == "today":
        return now.replace(hour=0, minute=0, second=0, microsecond=0)
    if lowered == "tomorrow":
        return (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    for fmt in ("%Y-%m-%d", "%d.%m.%Y", "%d/%m/%Y"):
        try:
            return datetime.strptime(token, fmt)
        except ValueError:
            continue
    return None


def parse_period(
    text: str, now: datetime | None = None, default_date: datetime | None = None
) -> tuple[datetime | None, datetime | None]:
    """Parse '2026-12-01 08:00 to 2026-12-02 18:00', 'on 2026-12-01 from 08:00 to 18:00', 'tomorrow 9:00-17:00'.

    Dates and times are tokenised independently; each time uses the most recent date mentioned before it
    (or ``default_date``), so a single date may be followed by several times.
    """
    now = now or datetime.now()
    found: list[tuple[datetime, bool]] = []
    current = default_date.replace(hour=0, minute=0, second=0, microsecond=0) if default_date else None
    date_is_new = False
    for m in _DATE_OR_TIME.finditer(text):
        if m.group("date"):
            current, date_is_new = _parse_date(m.group("date"), now), True
            continue
        if current is None:
            continue
        hour, minute = (int(x) for x in re.split(r"[:.]", m.group("time")))
        if hour > 23 or minute > 59:
            continue
        found.append((current.replace(hour=hour, minute=minute), date_is_new))
        date_is_new = False
    if not found:
        return None, None
    start = found[0][0]
    end = found[1][0] if len(found) > 1 else None
    if end and end <= start and not found[1][1]:
        end += timedelta(days=1)  # "22:00 to 06:00" means overnight
    return start, end


def rule_based_extract(
    message: str, awaiting: str | None, now: datetime | None = None, default_date: datetime | None = None
) -> ReservationExtraction:
    now = now or datetime.now()
    result = ReservationExtraction()
    text = message.strip()

    name_match = _NAME_INTRO_STRONG.search(text)
    if name_match is None and awaiting in ("first_name", "last_name"):
        name_match = _NAME_INTRO_WEAK.search(text)
    if m := name_match:
        result.first_name = m.group(1).capitalize()
        if m.group(2) and m.group(2).lower() not in ("and", "my", "car", "i"):
            result.last_name = m.group(2).capitalize()
    if m := _PLATE_INTRO.search(text):
        result.car_number = normalize_plate(m.group(1))

    start, end = parse_period(text, now, default_date if awaiting == "end" else None)
    result.start, result.end = start, end

    lowered = f" {text.lower()} "
    for space_type, words in _SPACE_WORDS.items():
        if any(w in lowered for w in words):
            result.space_type = space_type

    # Slot-directed answers: a bare value replying to the question we just asked.
    words = text.replace(",", " ").split()
    is_bare = 0 < len(words) <= 3 and not any(w.lower().strip(".!") in _STOP_WORDS for w in words)
    if awaiting in ("first_name", "last_name") and not (result.first_name or result.last_name) and is_bare:
        if awaiting == "first_name" and len(words) >= 2:
            result.first_name, result.last_name = words[0].capitalize(), " ".join(words[1:]).title()
        elif awaiting == "first_name":
            result.first_name = words[0].capitalize()
        else:
            result.last_name = " ".join(words).title()
    elif awaiting == "car_number" and not result.car_number and is_bare and any(c.isdigit() for c in text):
        result.car_number = normalize_plate(text)
    elif awaiting == "end" and result.start and not result.end:
        result.end, result.start = result.start, None
    return result
