"""Parse dates written in many common formats into :class:`datetime.date` values.

Recognized shapes (case-insensitive, optional weekday names and ordinal suffixes
are ignored):

* ISO style: ``2024-03-05``, ``2024/03/05``, ``2024.03.05``, ``20240305``
* Numeric with a day-first or month-first reading: ``05/03/2024``, ``05-03-24``
* Day, month name, year: ``5 March 2024``, ``5-Mar-24``, ``5th March 2024``
* Month name, day, year: ``March 5 2024``, ``Mar 5th, 2024``, ``March-05-2024``

Ambiguous numeric dates (both leading numbers are 12 or less and differ, such as
``05/03/2024``) are resolved by an explicit :class:`AmbiguityPolicy`. The default
is to raise, so a caller never silently receives the wrong month.
"""
from __future__ import annotations

import datetime as dt
import enum
import logging
import re

from .text import normalize_unicode

logger = logging.getLogger(__name__)

MIN_YEAR = 1900
MAX_YEAR = 2100

MONTH_NAMES: tuple[str, ...] = (
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
)

MONTH_LOOKUP: dict[str, int] = {}
for _number, _name in enumerate(MONTH_NAMES, start=1):
    MONTH_LOOKUP[_name] = _number
    MONTH_LOOKUP[_name[:3]] = _number
MONTH_LOOKUP["sept"] = 9

_WEEKDAY_RE = re.compile(
    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday"
    r"|mon|tues|tue|wed|thurs|thur|thu|fri|sat|sun)\b\.?,?"
)
_ORDINAL_RE = re.compile(r"(?<=\d)(?:st|nd|rd|th)\b")
_ISO_RE = re.compile(r"(\d{4})([-/.])(\d{1,2})\2(\d{1,2})")
_COMPACT_RE = re.compile(r"(\d{4})(\d{2})(\d{2})")
_NUMERIC_RE = re.compile(r"(\d{1,2})([-/.])(\d{1,2})\2(\d{4}|\d{2})")
_DAY_MONTH_NAME_RE = re.compile(r"(\d{1,2})[\s\-/.,]*([a-z]{3,9})\.?[\s\-/.,]*(\d{4}|\d{2})")
# The day and year must be separated, otherwise "March 2024" would read as March 20, 2024.
_MONTH_NAME_DAY_RE = re.compile(r"([a-z]{3,9})\.?[\s\-/.,]*(\d{1,2})[\s\-/.,]+(\d{4}|\d{2})")


class DateParseError(ValueError):
    """Raised when a string cannot be turned into one unambiguous calendar date."""


class AmbiguityPolicy(str, enum.Enum):
    """How to read numeric dates whose day and month are both 12 or less.

    * ``DAYFIRST``: ``05/03/2024`` means 5 March 2024 (common in India and Europe).
    * ``MONTHFIRST``: ``05/03/2024`` means May 3 2024 (common in the US).
    * ``RAISE``: refuse to guess and raise :class:`DateParseError`.
    """

    DAYFIRST = "dayfirst"
    MONTHFIRST = "monthfirst"
    RAISE = "raise"


def _coerce_policy(value: AmbiguityPolicy | str) -> AmbiguityPolicy:
    """Accept an enum member or its string value."""
    if isinstance(value, AmbiguityPolicy):
        return value
    if isinstance(value, str):
        try:
            return AmbiguityPolicy(value.lower())
        except ValueError as exc:
            raise ValueError(f"unknown ambiguity policy: {value!r}") from exc
    raise TypeError(f"policy must be an AmbiguityPolicy or str, got {type(value).__name__}")


def _clean(text: str) -> str:
    """Lower-case the input and strip decorations that do not change the date."""
    value = normalize_unicode(text, ascii_punctuation=True).strip().lower()
    value = _ORDINAL_RE.sub("", value)
    value = _WEEKDAY_RE.sub(" ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip(" ,.")


def _expand_year(token: str, pivot: int) -> int:
    """Turn a two- or four-digit year token into a full year within range.

    Two-digit years below ``pivot`` map to 20xx and the rest to 19xx.
    """
    year = int(token)
    if len(token) == 2:
        year = 2000 + year if year < pivot else 1900 + year
    if not MIN_YEAR <= year <= MAX_YEAR:
        raise DateParseError(f"year {year} is outside {MIN_YEAR}..{MAX_YEAR}")
    return year


def _build(year: int, month: int, day: int, original: str) -> dt.date:
    """Construct a date and convert calendar errors into :class:`DateParseError`."""
    try:
        return dt.date(year, month, day)
    except ValueError as exc:
        raise DateParseError(f"invalid calendar date in {original!r}: {exc}") from exc


def _month_number(name: str, original: str) -> int:
    """Look up an English month name or three-letter abbreviation."""
    month = MONTH_LOOKUP.get(name)
    if month is None:
        raise DateParseError(f"unknown month name {name!r} in {original!r}")
    return month


def _resolve_numeric(first: int, second: int, policy: AmbiguityPolicy, original: str) -> tuple[int, int]:
    """Return ``(day, month)`` for a numeric pair using the ambiguity policy."""
    if first > 12 and second > 12:
        raise DateParseError(f"neither number can be a month in {original!r}")
    if first > 12:
        return first, second
    if second > 12:
        return second, first
    if first == second:
        return first, first
    if policy is AmbiguityPolicy.DAYFIRST:
        return first, second
    if policy is AmbiguityPolicy.MONTHFIRST:
        return second, first
    raise DateParseError(
        f"ambiguous numeric date {original!r}: pass dayfirst or monthfirst explicitly"
    )


def _numeric_match(cleaned: str) -> tuple[int, int, str] | None:
    """Return ``(first, second, year_token)`` for an ambiguous-capable numeric date."""
    match = _NUMERIC_RE.fullmatch(cleaned)
    if match is None:
        return None
    return int(match.group(1)), int(match.group(3)), match.group(4)


def parse_date(
    text: str | dt.date,
    *,
    ambiguous: AmbiguityPolicy | str = AmbiguityPolicy.RAISE,
    two_digit_pivot: int = 50,
) -> dt.date:
    """Parse ``text`` into a :class:`datetime.date`.

    Args:
        text: A date string. ``date`` and ``datetime`` objects are returned as dates.
        ambiguous: Policy for numeric dates such as ``05/03/2024``. Accepts an
            :class:`AmbiguityPolicy` or its string value.
        two_digit_pivot: Two-digit years below this value are read as 20xx, the rest
            as 19xx. Must be between 0 and 99.

    Raises:
        TypeError: If ``text`` is neither a string nor a date.
        DateParseError: If the format is unknown, the date does not exist, the year
            is out of range, or a numeric date is ambiguous under ``RAISE``.
    """
    if isinstance(text, dt.datetime):
        return text.date()
    if isinstance(text, dt.date):
        return text
    if not isinstance(text, str):
        raise TypeError(f"expected str or date, got {type(text).__name__}")
    if isinstance(two_digit_pivot, bool) or not 0 <= two_digit_pivot <= 99:
        raise ValueError("two_digit_pivot must be between 0 and 99")
    policy = _coerce_policy(ambiguous)

    cleaned = _clean(text)
    if not cleaned:
        raise DateParseError("empty date string")

    match = _ISO_RE.fullmatch(cleaned)
    if match is not None:
        year = _expand_year(match.group(1), two_digit_pivot)
        return _build(year, int(match.group(3)), int(match.group(4)), text)

    match = _COMPACT_RE.fullmatch(cleaned)
    if match is not None:
        year = _expand_year(match.group(1), two_digit_pivot)
        return _build(year, int(match.group(2)), int(match.group(3)), text)

    numeric = _numeric_match(cleaned)
    if numeric is not None:
        first, second, year_token = numeric
        year = _expand_year(year_token, two_digit_pivot)
        day, month = _resolve_numeric(first, second, policy, text)
        return _build(year, month, day, text)

    match = _DAY_MONTH_NAME_RE.fullmatch(cleaned)
    if match is not None:
        year = _expand_year(match.group(3), two_digit_pivot)
        month = _month_number(match.group(2), text)
        return _build(year, month, int(match.group(1)), text)

    match = _MONTH_NAME_DAY_RE.fullmatch(cleaned)
    if match is not None:
        year = _expand_year(match.group(3), two_digit_pivot)
        month = _month_number(match.group(1), text)
        return _build(year, month, int(match.group(2)), text)

    raise DateParseError(f"unrecognized date format: {text!r}")


def try_parse_date(
    text: str | dt.date,
    *,
    ambiguous: AmbiguityPolicy | str = AmbiguityPolicy.RAISE,
    two_digit_pivot: int = 50,
) -> dt.date | None:
    """Like :func:`parse_date` but returns ``None`` instead of raising :class:`DateParseError`.

    Type errors (a non-string argument) still propagate.
    """
    try:
        return parse_date(text, ambiguous=ambiguous, two_digit_pivot=two_digit_pivot)
    except DateParseError as exc:
        logger.debug("date parse failed: %s", exc)
        return None


def is_ambiguous_numeric(text: str) -> bool:
    """Return True when ``text`` is a numeric date that a policy must disambiguate.

    That means both leading numbers are at most 12 and they differ, so ``05/03/2024``
    is ambiguous, while ``13/03/2024`` (day-first only) and ``03/03/2024`` are not.
    """
    if not isinstance(text, str):
        raise TypeError(f"expected str, got {type(text).__name__}")
    numeric = _numeric_match(_clean(text))
    if numeric is None:
        return False
    first, second, _ = numeric
    return first <= 12 and second <= 12 and first != second


__all__ = [
    "AmbiguityPolicy",
    "DateParseError",
    "MAX_YEAR",
    "MIN_YEAR",
    "MONTH_LOOKUP",
    "MONTH_NAMES",
    "is_ambiguous_numeric",
    "parse_date",
    "try_parse_date",
]
