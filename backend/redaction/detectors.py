"""Regex detectors for personal and financial identifiers.

Every detector produces candidate matches from one or more regular expressions
and then validates each candidate with a checksum or a structural rule.
Candidates that fail validation are discarded, which keeps ordinary digit runs
(order numbers, timestamps, invoice totals) from being redacted by mistake.

Detectors return :class:`Span` objects. A span carries the entity type, the
character offsets, a confidence score in ``(0, 1]`` and the name of the detector
that produced it. The raw matched value is stored on the span so the redactor
can normalise it, but it is excluded from ``repr`` so it does not leak into logs.

Known limitation: payment-card detection checks whole digit runs. A card number
directly followed by another number separated only by a space or dash is merged
into one run and is then missed. Splitting such runs would produce false
positives on ordinary numbers, so the trade-off is deliberate.
"""
from __future__ import annotations

import ipaddress
import logging
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Final, NamedTuple

logger = logging.getLogger(__name__)

ENTITY_EMAIL: Final[str] = "EMAIL"
ENTITY_PHONE: Final[str] = "PHONE"
ENTITY_AADHAAR: Final[str] = "AADHAAR"
ENTITY_PAN: Final[str] = "PAN"
ENTITY_CREDIT_CARD: Final[str] = "CREDIT_CARD"
ENTITY_IBAN: Final[str] = "IBAN"
ENTITY_SSN: Final[str] = "SSN"
ENTITY_IPV4: Final[str] = "IPV4"

KNOWN_ENTITY_TYPES: Final[frozenset[str]] = frozenset(
    {
        ENTITY_EMAIL,
        ENTITY_PHONE,
        ENTITY_AADHAAR,
        ENTITY_PAN,
        ENTITY_CREDIT_CARD,
        ENTITY_IBAN,
        ENTITY_SSN,
        ENTITY_IPV4,
    }
)

# Higher priority wins when two spans overlap. Identifiers with a checksum rank
# above heuristic ones, so a validated Aadhaar number beats a phone match that
# happens to cover the same digits.
ENTITY_PRIORITY: Final[dict[str, int]] = {
    ENTITY_AADHAAR: 90,
    ENTITY_CREDIT_CARD: 85,
    ENTITY_IBAN: 80,
    ENTITY_PAN: 75,
    ENTITY_SSN: 70,
    ENTITY_EMAIL: 65,
    ENTITY_PHONE: 60,
    ENTITY_IPV4: 40,
}

# Caller-supplied literal terms are an explicit instruction, so they outrank
# every built-in detector.
CUSTOM_ENTITY_PRIORITY: Final[int] = 100


def priority_for(entity_type: str) -> int:
    """Return the overlap-resolution priority for an entity type."""
    return ENTITY_PRIORITY.get(entity_type, CUSTOM_ENTITY_PRIORITY)


@dataclass(frozen=True, slots=True)
class Span:
    """A detected sensitive region of a text.

    Attributes:
        start: Inclusive character offset where the match begins.
        end: Exclusive character offset where the match ends.
        entity_type: Category such as ``EMAIL`` or ``AADHAAR``.
        value: The raw matched text. Hidden from ``repr``.
        confidence: Evidence strength in ``(0, 1]``.
        detector: Name of the detector that produced the span.
    """

    start: int
    end: int
    entity_type: str
    value: str = field(repr=False)
    confidence: float
    detector: str

    def __post_init__(self) -> None:
        if self.start < 0 or self.end <= self.start:
            raise ValueError(f"invalid span bounds [{self.start}, {self.end})")
        if not 0.0 < self.confidence <= 1.0:
            raise ValueError(f"confidence must be in (0, 1], got {self.confidence}")
        if len(self.value) != self.end - self.start:
            raise ValueError("span value length does not match its bounds")
        if not self.entity_type:
            raise ValueError("entity_type is required")

    @property
    def length(self) -> int:
        """Number of characters covered by the span."""
        return self.end - self.start

    def overlaps(self, other: Span) -> bool:
        """Return True when the two spans share at least one character."""
        return self.start < other.end and other.start < self.end


class Candidate(NamedTuple):
    """A raw match produced by a scanner, before it becomes a :class:`Span`."""

    start: int
    end: int
    value: str
    confidence: float


ScanFn = Callable[[str], list[Candidate]]


@dataclass(frozen=True)
class Detector:
    """Pairs a scanner with an entity type and a minimum confidence.

    Args:
        name: Stable identifier used in audit output.
        entity_type: Entity type assigned to every span this detector emits.
        scan: Callable returning candidates for a text.
        min_confidence: Candidates scoring below this value are dropped.
    """

    name: str
    entity_type: str
    scan: ScanFn = field(repr=False, compare=False)
    min_confidence: float = 0.0

    def __post_init__(self) -> None:
        if not self.name or not self.entity_type:
            raise ValueError("detector name and entity_type are required")
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError("min_confidence must be between 0 and 1")

    def detect(self, text: str) -> list[Span]:
        """Return validated spans for ``text`` sorted by start offset."""
        if not text:
            return []
        seen: set[tuple[int, int]] = set()
        spans: list[Span] = []
        for cand in self.scan(text):
            key = (cand.start, cand.end)
            if key in seen or cand.confidence < self.min_confidence:
                continue
            seen.add(key)
            spans.append(
                Span(
                    start=cand.start,
                    end=cand.end,
                    entity_type=self.entity_type,
                    value=cand.value,
                    confidence=cand.confidence,
                    detector=self.name,
                )
            )
        spans.sort(key=lambda s: (s.start, -s.end))
        logger.debug("detector %s accepted %d span(s)", self.name, len(spans))
        return spans


# ---------------------------------------------------------------------------
# Checksum and structural validators
# ---------------------------------------------------------------------------

# Verhoeff dihedral-group tables (D5), as used by UIDAI for Aadhaar numbers.
_VERHOEFF_D: Final[tuple[tuple[int, ...], ...]] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P: Final[tuple[tuple[int, ...], ...]] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)
_VERHOEFF_INV: Final[tuple[int, ...]] = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)

_PAN_STRUCTURE: Final[re.Pattern[str]] = re.compile(r"[A-Z]{3}[ABCFGHLJPT][A-Z][0-9]{4}[A-Z]")
_IBAN_STRUCTURE: Final[re.Pattern[str]] = re.compile(r"[A-Z]{2}[0-9]{2}[A-Z0-9]{11,30}")
_ASCII_DIGITS: Final[re.Pattern[str]] = re.compile(r"[0-9]+")


def _only_digits(value: str) -> str:
    return "".join(ch for ch in value if "0" <= ch <= "9")


def verhoeff_checksum_valid(digits: str) -> bool:
    """Return True when ``digits`` (check digit included) passes the Verhoeff test."""
    if not _ASCII_DIGITS.fullmatch(digits):
        return False
    c = 0
    for i, ch in enumerate(reversed(digits)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


def verhoeff_check_digit(payload: str) -> int:
    """Compute the Verhoeff check digit to append to ``payload``.

    Raises:
        ValueError: If ``payload`` is empty or contains non-digit characters.
    """
    if not _ASCII_DIGITS.fullmatch(payload):
        raise ValueError("payload must contain only ASCII digits")
    c = 0
    for i, ch in enumerate(reversed(payload)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[(i + 1) % 8][int(ch)]]
    return _VERHOEFF_INV[c]


def is_valid_aadhaar(digits: str) -> bool:
    """Validate a 12-digit Aadhaar number: first digit 2-9 and Verhoeff checksum."""
    return len(digits) == 12 and digits[0] in "23456789" and verhoeff_checksum_valid(digits)


def luhn_valid(digits: str) -> bool:
    """Return True when a digit string passes the Luhn mod-10 check."""
    if not _ASCII_DIGITS.fullmatch(digits):
        return False
    total = 0
    for i, ch in enumerate(reversed(digits)):
        n = int(ch)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        total += n
    return total % 10 == 0


_DISCOVER_HEAD3: Final[frozenset[str]] = frozenset({"644", "645", "646", "647", "648", "649"})


def card_brand(digits: str) -> str | None:
    """Infer the card network from its prefix and length.

    Returns None when the prefix is not one of the networks this module knows.
    The input is expected to be a digit string of at least four characters.
    """
    n = len(digits)
    head2, head3, head4 = digits[:2], digits[:3], digits[:4]
    if head2 and digits.startswith("4") and n in (13, 16, 19):
        return "VISA"
    if n == 16 and (51 <= int(head2) <= 55 or 2221 <= int(head4) <= 2720):
        return "MASTERCARD"
    if n == 15 and head2 in ("34", "37"):
        return "AMEX"
    if 16 <= n <= 19 and (head4 == "6011" or head2 == "65" or head3 in _DISCOVER_HEAD3):
        return "DISCOVER"
    if n == 16 and (head3 == "508" or head2 in ("81", "82")):
        return "RUPAY"
    if n == 14 and head2 in ("30", "36", "38"):
        return "DINERS"
    return None


def iban_checksum_valid(iban: str) -> bool:
    """Validate an IBAN with the ISO 13616 mod-97 check.

    Spaces are ignored and letters are case-insensitive. The length must be
    between 15 and 34 characters, which covers every registered IBAN format.
    """
    compact = iban.replace(" ", "").upper()
    if not 15 <= len(compact) <= 34 or not _IBAN_STRUCTURE.fullmatch(compact):
        return False
    rearranged = compact[4:] + compact[:4]
    numeric = "".join(str(int(ch, 36)) for ch in rearranged)
    return int(numeric) % 97 == 1


def pan_structure_valid(pan: str) -> bool:
    """Check the Indian PAN layout, including the holder-type character."""
    return _PAN_STRUCTURE.fullmatch(pan) is not None


def card_brand_confidence(digits: str) -> float:
    """Return higher confidence for cards whose prefix matches a known network."""
    return 0.95 if card_brand(digits) else 0.75


# ---------------------------------------------------------------------------
# Patterns and scorers
# ---------------------------------------------------------------------------

_EMAIL: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9._%+\-])[A-Za-z0-9._%+\-]{1,64}@"
    r"[A-Za-z0-9](?:[A-Za-z0-9\-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9\-]{0,61}[A-Za-z0-9])?)*"
    r"\.[A-Za-z]{2,24}(?![A-Za-z0-9\-])"
)
_PHONE_IN: Final[re.Pattern[str]] = re.compile(
    r"(?<![\d+])(?:\+?91[\s-]?|0)?[6-9]\d{4}[\s-]?\d{5}(?!\d)"
)
_PHONE_INTL: Final[re.Pattern[str]] = re.compile(
    r"(?<![\w+])\+(?!91[\s.-]?[6-9])\d{1,3}(?:[\s.-]?\d){6,13}(?!\d)"
)
_AADHAAR: Final[re.Pattern[str]] = re.compile(r"(?<!\d)[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?!\d)")
_CARD_RUN: Final[re.Pattern[str]] = re.compile(r"(?<![0-9])[0-9](?:[ -]?[0-9])*(?![0-9])")
_IBAN_COMPACT: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9])[A-Z]{2}[0-9]{2}(?:[A-Z0-9]{11,30}|(?: [A-Z0-9]{4}){2,7}(?: [A-Z0-9]{1,4})?)(?![A-Za-z0-9])"
)
_PAN: Final[re.Pattern[str]] = re.compile(
    r"(?<![A-Za-z0-9])[A-Z]{3}[ABCFGHLJPT][A-Z][0-9]{4}[A-Z](?![A-Za-z0-9])"
)
_SSN: Final[re.Pattern[str]] = re.compile(
    r"(?<![\d-])(?!000|666|9\d{2})\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?![\d-])"
)
_IPV4: Final[re.Pattern[str]] = re.compile(
    r"(?<![\w.])(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}"
    r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)(?!\w|\.\d)"
)

_MIN_INTL_DIGITS: Final[int] = 8
_MAX_E164_DIGITS: Final[int] = 15
_BROADCAST: Final[ipaddress.IPv4Address] = ipaddress.IPv4Address("255.255.255.255")


def _scan_patterns(
    patterns: Sequence[re.Pattern[str]],
    scorer: Callable[[str], float | None],
) -> ScanFn:
    """Build a scanner that applies ``scorer`` to every match of ``patterns``.

    A scorer returns a confidence in ``(0, 1]`` to accept a match, or None to
    reject it.
    """

    def scan(text: str) -> list[Candidate]:
        out: list[Candidate] = []
        for pattern in patterns:
            for match in pattern.finditer(text):
                value = match.group(0)
                confidence = scorer(value)
                if confidence is None or confidence <= 0:
                    continue
                out.append(Candidate(match.start(), match.end(), value, min(confidence, 1.0)))
        return out

    return scan


def _score_email(value: str) -> float | None:
    local, sep, domain = value.rpartition("@")
    if not sep or not local or not domain:
        return None
    tld = domain.rsplit(".", 1)[-1]
    if not tld.isalpha() or len(tld) < 2 or ".." in domain:
        return None
    if local.startswith(".") or local.endswith(".") or ".." in local:
        # Unusual but still plausibly an address: redact, with lower confidence.
        return 0.6
    return 0.98


def _score_indian_phone(value: str) -> float | None:
    digits = _only_digits(value)
    if len(digits) == 12 and digits.startswith("91"):
        return 0.92
    if len(digits) == 11 and digits.startswith("0"):
        return 0.85
    if len(digits) == 10:
        return 0.8
    return None


def _score_intl_phone(value: str) -> float | None:
    digits = _only_digits(value)
    if _MIN_INTL_DIGITS <= len(digits) <= _MAX_E164_DIGITS:
        return 0.85
    return None


def _score_aadhaar(value: str) -> float | None:
    digits = _only_digits(value)
    return 0.95 if is_valid_aadhaar(digits) else None


def _score_card(value: str) -> float | None:
    digits = _only_digits(value)
    if not 13 <= len(digits) <= 19 or not luhn_valid(digits):
        return None
    return card_brand_confidence(digits)


def _score_iban(value: str) -> float | None:
    return 0.95 if iban_checksum_valid(value) else None


def _score_pan(value: str) -> float | None:
    return 0.9 if pan_structure_valid(value) else None


def _score_ssn(value: str) -> float | None:
    return 0.85 if _SSN.fullmatch(value) else None


def _score_ipv4(value: str) -> float | None:
    try:
        address = ipaddress.IPv4Address(value)
    except ValueError:
        return None
    if address.is_unspecified or address == _BROADCAST or address.is_multicast:
        return None
    if address.is_loopback:
        return 0.6
    return 0.9


# ---------------------------------------------------------------------------
# Detector factories
# ---------------------------------------------------------------------------


def email_detector(min_confidence: float = 0.0) -> Detector:
    """Detector for e-mail addresses."""
    return Detector("email", ENTITY_EMAIL, _scan_patterns([_EMAIL], _score_email), min_confidence)


def indian_phone_detector(min_confidence: float = 0.0) -> Detector:
    """Detector for Indian mobile numbers with optional +91 or 0 prefix."""
    return Detector("phone_in", ENTITY_PHONE, _scan_patterns([_PHONE_IN], _score_indian_phone), min_confidence)


def international_phone_detector(min_confidence: float = 0.0) -> Detector:
    """Detector for E.164-style numbers written with a leading ``+``."""
    return Detector("phone_intl", ENTITY_PHONE, _scan_patterns([_PHONE_INTL], _score_intl_phone), min_confidence)


def aadhaar_detector(min_confidence: float = 0.0) -> Detector:
    """Detector for Aadhaar numbers that pass the Verhoeff checksum."""
    return Detector("aadhaar", ENTITY_AADHAAR, _scan_patterns([_AADHAAR], _score_aadhaar), min_confidence)


def pan_detector(min_confidence: float = 0.0) -> Detector:
    """Detector for Indian Permanent Account Numbers."""
    return Detector("pan", ENTITY_PAN, _scan_patterns([_PAN], _score_pan), min_confidence)


def card_detector(min_confidence: float = 0.0) -> Detector:
    """Detector for 13-19 digit payment card numbers that pass Luhn."""
    return Detector("credit_card", ENTITY_CREDIT_CARD, _scan_patterns([_CARD_RUN], _score_card), min_confidence)


def iban_detector(min_confidence: float = 0.0) -> Detector:
    """Detector for IBANs in compact or four-character-grouped form."""
    return Detector("iban", ENTITY_IBAN, _scan_patterns([_IBAN_COMPACT], _score_iban), min_confidence)


def ssn_detector(min_confidence: float = 0.0) -> Detector:
    """Detector for dashed US SSN-style numbers with the invalid area ranges excluded."""
    return Detector("ssn", ENTITY_SSN, _scan_patterns([_SSN], _score_ssn), min_confidence)


def ipv4_detector(min_confidence: float = 0.0) -> Detector:
    """Detector for dotted-quad IPv4 addresses."""
    return Detector("ipv4", ENTITY_IPV4, _scan_patterns([_IPV4], _score_ipv4), min_confidence)


def literal_detector(term: str, entity_type: str, *, case_sensitive: bool = False) -> Detector:
    """Detector for a fixed term, such as a customer name or project code.

    Word boundaries are enforced on sides where the term begins or ends with a
    word character, so ``"Ann"`` does not match inside ``"Annual"``.

    Raises:
        ValueError: If the term is blank.
    """
    cleaned = term.strip()
    if not cleaned:
        raise ValueError("literal term must not be blank")
    left = r"(?<!\w)" if cleaned[0].isalnum() or cleaned[0] == "_" else ""
    right = r"(?!\w)" if cleaned[-1].isalnum() or cleaned[-1] == "_" else ""
    flags = 0 if case_sensitive else re.IGNORECASE
    pattern = re.compile(f"{left}{re.escape(cleaned)}{right}", flags)
    return Detector(f"literal:{entity_type}", entity_type, _scan_patterns([pattern], lambda _v: 1.0))


def default_detectors(min_confidence: float = 0.0) -> list[Detector]:
    """Return one detector per built-in identifier type."""
    return [
        aadhaar_detector(min_confidence),
        pan_detector(min_confidence),
        card_detector(min_confidence),
        iban_detector(min_confidence),
        ssn_detector(min_confidence),
        email_detector(min_confidence),
        indian_phone_detector(min_confidence),
        international_phone_detector(min_confidence),
        ipv4_detector(min_confidence),
    ]


def detect_entities(text: str, detectors: Sequence[Detector] | None = None) -> list[Span]:
    """Run detectors over ``text`` and return all spans sorted by position.

    Spans from different detectors may overlap; resolving overlaps is the
    redactor's job.
    """
    active = list(detectors) if detectors is not None else default_detectors()
    spans: list[Span] = []
    for detector in active:
        spans.extend(detector.detect(text))
    spans.sort(key=lambda s: (s.start, -s.end, s.entity_type))
    return spans
