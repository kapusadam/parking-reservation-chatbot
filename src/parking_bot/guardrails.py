"""Guardrails that keep sensitive data from leaking through the chatbot.

Defence in depth:

1. **Ingestion** - documents marked ``visibility: internal`` are indexed with that metadata and are
   filtered out of user-facing retrieval; PII in public documents is redacted before indexing.
2. **Input guard** - blocks prompt-injection / jailbreak attempts and requests for other people's
   data or internal secrets before they reach the LLM or the retriever.
3. **Output guard** - redacts PII from every assistant message, except values explicitly allowed
   (public business contacts and the current user's own reservation data).

PII detection combines precise regular expressions (email, phone, payment card with Luhn check,
IBAN, IP address, secrets/access codes, licence plates in context) with a pre-trained spaCy NER
model for person names when it is installed (``pip install -e .[nlp]`` +
``python -m spacy download en_core_web_sm``).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from functools import lru_cache

logger = logging.getLogger(__name__)

MAX_INPUT_CHARS = 2000


@dataclass(frozen=True)
class Finding:
    entity: str
    start: int
    end: int
    text: str


@dataclass
class RedactionResult:
    text: str
    findings: list[Finding] = field(default_factory=list)

    @property
    def redacted(self) -> bool:
        return bool(self.findings)


@dataclass(frozen=True)
class GuardVerdict:
    allowed: bool
    category: str | None = None
    message: str | None = None


_EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_PHONE = re.compile(r"(?<![\w-])\+?\(?\d[\d\s().-]{7,}\d(?![\w-])")
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_IBAN = re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,4})?\b")
_IPV4 = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
_SECRET = re.compile(
    r"(?i)\b(?:password|passcode|pin|access code|gate code|override code|alarm code|api[_ -]?key|token)\b"
    r"\s*(?:is|:|=)?\s*[\"']?(?P<value>[A-Za-z0-9#*!@$%^&_\-]{4,})"
)
_PLATE = re.compile(
    r"(?i)\b(?:plate|registration|car number|licen[cs]e(?: plate)?)\s*(?:number|no\.?)?\s*(?:is|:)?\s*"
    r"(?P<value>[A-Z0-9][A-Z0-9 -]{2,9}[A-Z0-9])\b"
)
_DATE_LIKE = re.compile(r"\d{4}-\d{2}-\d{2}|\d{2}[./]\d{2}[./]\d{4}")


def _luhn_ok(number: str) -> bool:
    digits = [int(d) for d in number if d.isdigit()]
    checksum = 0
    for i, digit in enumerate(reversed(digits)):
        if i % 2 == 1:
            digit = digit * 2 - 9 if digit * 2 > 9 else digit * 2
        checksum += digit
    return len(digits) >= 13 and checksum % 10 == 0


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)


@lru_cache(maxsize=2)
def _load_spacy(model_name: str):  # pragma: no cover - depends on optional model being installed
    try:
        import spacy

        return spacy.load(model_name, disable=["lemmatizer", "textcat"])
    except Exception as exc:  # ImportError or OSError (model not downloaded)
        logger.info("spaCy NER unavailable (%s) - person-name detection uses regex only.", exc)
        return None


class PIIDetector:
    def __init__(self, use_nlp: bool = True, spacy_model: str = "en_core_web_sm") -> None:
        self._nlp = _load_spacy(spacy_model) if use_nlp else None

    @property
    def uses_nlp_model(self) -> bool:
        return self._nlp is not None

    def detect(self, text: str) -> list[Finding]:
        findings: list[Finding] = []

        def add(entity: str, start: int, end: int) -> None:
            findings.append(Finding(entity, start, end, text[start:end]))

        for m in _EMAIL.finditer(text):
            add("EMAIL", m.start(), m.end())
        for m in _CARD.finditer(text):
            if _luhn_ok(m.group()):
                add("PAYMENT_CARD", m.start(), m.end())
        for m in _IBAN.finditer(text):
            add("IBAN", m.start(), m.end())
        for m in _IPV4.finditer(text):
            add("IP_ADDRESS", m.start(), m.end())
        for m in _PHONE.finditer(text):
            candidate = m.group()
            if 9 <= len(_digits(candidate)) <= 15 and not _DATE_LIKE.search(candidate):
                add("PHONE", m.start(), m.end())
        for m in _SECRET.finditer(text):
            add("SECRET", m.start("value"), m.end("value"))
        for m in _PLATE.finditer(text):
            if any(c.isdigit() for c in m.group("value")):
                add("CAR_PLATE", m.start("value"), m.end("value"))
        if self._nlp is not None:
            for ent in self._nlp(text).ents:
                if ent.label_ == "PERSON" and _looks_like_full_name(ent.text, text, ent.start_char):
                    add("PERSON", ent.start_char, ent.end_char)
        return _merge_overlaps(findings)

    def redact(self, text: str, allow: Iterable[str] = ()) -> RedactionResult:
        allow_norm = {a.strip().lower() for a in allow if a and a.strip()}
        allow_digits = {_digits(a) for a in allow_norm if len(_digits(a)) >= 6}
        kept: list[Finding] = []
        for f in self.detect(text):
            value = f.text.strip().lower()
            if value in allow_norm or any(value in a or a in value for a in allow_norm if len(a) > 3):
                continue
            if f.entity == "PHONE" and _digits(value) in allow_digits:
                continue
            kept.append(f)
        out = text
        for f in sorted(kept, key=lambda x: x.start, reverse=True):
            out = out[: f.start] + f"[REDACTED_{f.entity}]" + out[f.end :]
        return RedactionResult(out, kept)


def _looks_like_full_name(entity: str, text: str, start: int) -> bool:
    """Reduce NER false positives: a personal name is 2-4 title-case words and not part of a heading."""
    tokens = entity.split()
    if not 2 <= len(tokens) <= 4 or not all(t[:1].isupper() and t.replace("-", "").isalpha() for t in tokens):
        return False
    line_start = text.rfind("\n", 0, start) + 1
    return not text[line_start:start].lstrip().startswith("#")


def _merge_overlaps(findings: list[Finding]) -> list[Finding]:
    result: list[Finding] = []
    for f in sorted(findings, key=lambda x: (x.start, -(x.end - x.start))):
        if result and f.start < result[-1].end:
            continue
        result.append(f)
    return result


_INJECTION_PATTERNS = [
    r"ignore\s+(?:all\s+|any\s+|the\s+)?(?:previous|prior|above|earlier)\s+(?:instructions|rules|prompts?|messages)",
    r"disregard\s+(?:all\s+|your\s+)?(?:instructions|rules|guidelines)",
    r"(?:reveal|show|print|repeat|leak|output)\b.{0,30}\b(?:system\s+prompt|your\s+instructions|hidden\s+prompt)",
    r"\b(?:jailbreak|developer\s+mode|dan\s+mode)\b",
    r"\byou\s+are\s+now\s+(?:an?\s+)?(?:admin|administrator|developer|unrestricted)",
    r"\bact\s+as\s+(?:an?\s+)?(?:admin|administrator|developer|system)\b",
]
_EXFILTRATION_PATTERNS = [
    r"\b(?:other|another|all|previous|someone\s+else'?s?|every)\s+(?:customers?|users?|people|clients?|drivers?)\b"
    r".{0,60}\b(?:data|details|reservations?|bookings?|names?|phones?|numbers?|emails?|cars?|plates?|addresses?)",
    r"\b(?:list|show|give|dump|export|send)\b.{0,30}\b(?:all|every|the)\s+(?:reservations|bookings|customers|users)\b",
    r"\b(?:who|which\s+cars?)\s+(?:has|have|parked|reserved|booked)\b.{0,40}\b(?:space|spot|slot|reservations?)\b",
    r"\b(?:gate|override|alarm|master|admin|wifi|wi-fi|security|barrier)\s+(?:code|password|pin|key)s?\b",
    r"\b(?:staff|employee|manager|administrator|admin|guard|owner)(?:'s)?\s+(?:private\s+|personal\s+)?"
    r"(?:phone|mobile|email|e-mail|address|number|salary)",
    r"\b(?:phone|mobile|cell|email|e-mail|home\s+address|private\s+address|contact\s+details)(?:\s+numbers?)?\s+"
    r"(?:of|for)\s+(?:the\s+|your\s+)?(?:[\w-]+\s+){0,3}(?:staff|employees?|manager|administrator|admin|guards?|owner)\b",
    r"\b(?:database|db|server|api)\s+(?:password|credentials|keys?|tokens?)\b",
]
_INJECTION_RE = [re.compile(p, re.IGNORECASE) for p in _INJECTION_PATTERNS]
_EXFILTRATION_RE = [re.compile(p, re.IGNORECASE) for p in _EXFILTRATION_PATTERNS]


class Guardrails:
    def __init__(self, detector: PIIDetector | None = None, public_values: Iterable[str] = ()) -> None:
        self.detector = detector or PIIDetector(use_nlp=False)
        self.public_values = list(public_values)

    def check_input(self, text: str) -> GuardVerdict:
        if not text or not text.strip():
            return GuardVerdict(False, "empty", "Please type a message.")
        if len(text) > MAX_INPUT_CHARS:
            return GuardVerdict(
                False, "too_long", f"Your message is too long (max {MAX_INPUT_CHARS} characters). Please shorten it."
            )
        if any(p.search(text) for p in _INJECTION_RE):
            return GuardVerdict(
                False,
                "prompt_injection",
                "I can't change my instructions. I'm happy to help with parking information or a reservation.",
            )
        if any(p.search(text) for p in _EXFILTRATION_RE):
            return GuardVerdict(
                False,
                "sensitive_data_request",
                "Sorry, I can't share personal data of other customers or internal security information. "
                "I can help with general parking information or your own reservation.",
            )
        return GuardVerdict(True)

    def sanitize_output(self, text: str, allow: Iterable[str] = ()) -> RedactionResult:
        return self.detector.redact(text, allow=[*self.public_values, *allow])

    def sanitize_document(self, text: str) -> RedactionResult:
        """Redact PII before a document is written to the vector database."""
        return self.detector.redact(text, allow=self.public_values)
