"""Conversions between English number words, ordinals, Roman numerals and integers.

Supported ranges:

* Cardinal words: integers from -999,999,999,999,999 to 999,999,999,999,999
  (``trillion`` is the largest scale word accepted).
* Ordinal words: ``first`` to ``ninetieth``, compound forms such as
  ``twenty-first`` or ``one hundred and first``, and bare ``hundredth``.
* Roman numerals: canonical forms for 1 to 3999.
"""
from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)

MAX_WORD_MAGNITUDE = 10**15 - 1

UNIT_VALUES: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}

TENS_VALUES: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

SCALE_VALUES: dict[str, int] = {
    "thousand": 10**3,
    "million": 10**6,
    "billion": 10**9,
    "trillion": 10**12,
}

# Ordinal words that stand alone (the final token of a compound ordinal).
ORDINAL_VALUES: dict[str, int] = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "eleventh": 11,
    "twelfth": 12,
    "thirteenth": 13,
    "fourteenth": 14,
    "fifteenth": 15,
    "sixteenth": 16,
    "seventeenth": 17,
    "eighteenth": 18,
    "nineteenth": 19,
    "twentieth": 20,
    "thirtieth": 30,
    "fortieth": 40,
    "fiftieth": 50,
    "sixtieth": 60,
    "seventieth": 70,
    "eightieth": 80,
    "ninetieth": 90,
    "hundredth": 100,
}

_UNIT_WORDS = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
    "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
    "sixteen", "seventeen", "eighteen", "nineteen",
]
_TENS_WORDS = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty",
    "ninety",
]
_SCALE_TABLE = [
    (10**12, "trillion"),
    (10**9, "billion"),
    (10**6, "million"),
    (10**3, "thousand"),
]
_NEGATIVE_WORDS = frozenset({"minus", "negative"})

_ROMAN_PAIRS = (
    (1000, "M"),
    (900, "CM"),
    (500, "D"),
    (400, "CD"),
    (100, "C"),
    (90, "XC"),
    (50, "L"),
    (40, "XL"),
    (10, "X"),
    (9, "IX"),
    (5, "V"),
    (4, "IV"),
    (1, "I"),
)
_ROMAN_CANONICAL_RE = re.compile(
    r"M{0,3}(?:CM|CD|D?C{0,3})(?:XC|XL|L?X{0,3})(?:IX|IV|V?I{0,3})"
)
_ROMAN_VALUES = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}


def _tokenize_words(text: str) -> list[str]:
    """Lower-case, split on whitespace and hyphens, and drop thousands commas."""
    cleaned = text.lower().replace(",", " ").replace("-", " ")
    return [token for token in cleaned.split() if token]


def words_to_int(text: str) -> int:
    """Convert English cardinal words to an integer.

    Examples: ``"one thousand two hundred and thirty-four"`` gives ``1234`` and
    ``"minus five"`` gives ``-5``. Hyphens and commas are ignored and the word
    ``and`` is accepted between parts.

    Raises:
        TypeError: If ``text`` is not a string.
        ValueError: If the words are unknown, out of order, or do not form a valid
            number (for example ``"five twenty"`` or ``"one thousand million"``).
    """
    if not isinstance(text, str):
        raise TypeError(f"expected str, got {type(text).__name__}")
    tokens = _tokenize_words(text)
    if not tokens:
        raise ValueError("no number words supplied")

    negative = False
    if tokens[0] in _NEGATIVE_WORDS:
        negative = True
        tokens = tokens[1:]
        if not tokens:
            raise ValueError("sign word without a number")
    if tokens[0] == "and" or tokens[-1] == "and":
        raise ValueError("'and' must sit between number words")
    if tokens == ["zero"]:
        return 0

    total = 0
    current = 0
    last_scale: int | None = None
    for token in tokens:
        if token == "and":
            continue
        if token == "zero":
            raise ValueError("'zero' cannot be combined with other number words")
        if token in UNIT_VALUES:
            value = UNIT_VALUES[token]
            remainder = current % 100
            if value >= 10:
                if remainder != 0:
                    raise ValueError(f"unexpected word {token!r} after {current}")
            else:
                allowed = remainder == 0 or (remainder >= 20 and remainder % 10 == 0)
                if not allowed:
                    raise ValueError(f"unexpected word {token!r} after {current}")
            current += value
        elif token in TENS_VALUES:
            if current % 100 != 0:
                raise ValueError(f"unexpected word {token!r} after {current}")
            current += TENS_VALUES[token]
        elif token == "hundred":
            if current == 0:
                current = 100
            elif current < 100:
                current *= 100
            else:
                raise ValueError("'hundred' must follow a number below one hundred")
        elif token in SCALE_VALUES:
            scale = SCALE_VALUES[token]
            if last_scale is not None and scale >= last_scale:
                raise ValueError(f"scale word {token!r} is out of order")
            if current >= 1000:
                raise ValueError(f"group before {token!r} is too large")
            total += (current or 1) * scale
            current = 0
            last_scale = scale
        else:
            raise ValueError(f"unknown number word: {token!r}")

    total += current
    if total > MAX_WORD_MAGNITUDE:
        raise ValueError("number exceeds the supported range")
    return -total if negative else total


def _below_hundred(number: int) -> str:
    """Words for 1..99."""
    if number < 20:
        return _UNIT_WORDS[number]
    tens, unit = divmod(number, 10)
    if unit == 0:
        return _TENS_WORDS[tens]
    return f"{_TENS_WORDS[tens]}-{_UNIT_WORDS[unit]}"


def _below_thousand(number: int) -> str:
    """Words for 1..999 using British style ``and`` before the tens part."""
    hundreds, rest = divmod(number, 100)
    parts: list[str] = []
    if hundreds:
        parts.append(f"{_UNIT_WORDS[hundreds]} hundred")
    if rest:
        if hundreds:
            parts.append("and")
        parts.append(_below_hundred(rest))
    return " ".join(parts)


def int_to_words(number: int) -> str:
    """Convert an integer to English words, the inverse of :func:`words_to_int`.

    Raises:
        TypeError: If ``number`` is not an ``int`` (booleans are rejected).
        ValueError: If the magnitude is at or above one quadrillion.
    """
    if isinstance(number, bool) or not isinstance(number, int):
        raise TypeError(f"expected int, got {type(number).__name__}")
    if abs(number) > MAX_WORD_MAGNITUDE:
        raise ValueError("number exceeds the supported range")
    if number == 0:
        return "zero"

    prefix = "minus " if number < 0 else ""
    remaining = abs(number)
    parts: list[str] = []
    for scale, scale_word in _SCALE_TABLE:
        if remaining >= scale:
            group, remaining = divmod(remaining, scale)
            parts.append(f"{_below_thousand(group)} {scale_word}")
    if remaining:
        parts.append(_below_thousand(remaining))
    return prefix + " ".join(parts)


def ordinal_to_int(text: str) -> int:
    """Convert an English ordinal word or compound ordinal to an integer.

    ``"first"`` gives 1, ``"twenty-first"`` gives 21, ``"one hundred and first"``
    gives 101 and ``"hundredth"`` gives 100.

    Raises:
        ValueError: If the final word is not an ordinal, or the prefix does not fit
            (for example ``"five first"``).
    """
    if not isinstance(text, str):
        raise TypeError(f"expected str, got {type(text).__name__}")
    tokens = _tokenize_words(text)
    if not tokens:
        raise ValueError("no ordinal supplied")
    last = tokens[-1]
    if last not in ORDINAL_VALUES:
        raise ValueError(f"not an ordinal word: {last!r}")
    value = ORDINAL_VALUES[last]
    prefix_tokens = tokens[:-1]
    while prefix_tokens and prefix_tokens[-1] == "and":
        prefix_tokens.pop()
    if not prefix_tokens:
        return value
    if value >= 100:
        raise ValueError(f"{last!r} cannot follow other words")
    prefix_text = " ".join(prefix_tokens)
    prefix = words_to_int(prefix_text)
    magnitude = 10 if value < 10 else 100
    if prefix % magnitude != 0 or prefix <= 0:
        raise ValueError(f"{prefix_text!r} does not combine with {last!r}")
    return prefix + value


def ordinal_suffix(number: int) -> str:
    """Return the English ordinal form of a non-negative integer, such as ``"21st"``.

    The teens (11, 12, 13) always take ``th``.
    """
    if isinstance(number, bool) or not isinstance(number, int):
        raise TypeError(f"expected int, got {type(number).__name__}")
    if number < 0:
        raise ValueError("ordinals must be non-negative")
    if 10 <= number % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(number % 10, "th")
    return f"{number}{suffix}"


def int_to_roman(number: int) -> str:
    """Convert an integer from 1 to 3999 to a Roman numeral.

    Raises:
        TypeError: If ``number`` is not an ``int``.
        ValueError: If the value is outside 1..3999.
    """
    if isinstance(number, bool) or not isinstance(number, int):
        raise TypeError(f"expected int, got {type(number).__name__}")
    if not 1 <= number <= 3999:
        raise ValueError("Roman numerals support values from 1 to 3999")
    pieces: list[str] = []
    remaining = number
    for value, symbol in _ROMAN_PAIRS:
        count, remaining = divmod(remaining, value)
        pieces.append(symbol * count)
    return "".join(pieces)


def is_roman(text: str) -> bool:
    """Return True when ``text`` is a canonical Roman numeral between I and MMMCMXCIX."""
    if not isinstance(text, str):
        return False
    candidate = text.strip().upper()
    return bool(candidate) and _ROMAN_CANONICAL_RE.fullmatch(candidate) is not None


def roman_to_int(text: str) -> int:
    """Convert a canonical Roman numeral (case-insensitive) to an integer.

    Non-canonical spellings such as ``"IIII"`` or ``"IC"`` are rejected so that
    every accepted input round-trips through :func:`int_to_roman`.

    Raises:
        ValueError: If the string is not a canonical Roman numeral.
    """
    if not isinstance(text, str):
        raise TypeError(f"expected str, got {type(text).__name__}")
    candidate = text.strip().upper()
    if not candidate or _ROMAN_CANONICAL_RE.fullmatch(candidate) is None:
        raise ValueError(f"not a canonical Roman numeral: {text!r}")
    total = 0
    previous = 0
    for symbol in reversed(candidate):
        value = _ROMAN_VALUES[symbol]
        if value < previous:
            total -= value
        else:
            total += value
            previous = value
    return total


__all__ = [
    "MAX_WORD_MAGNITUDE",
    "ORDINAL_VALUES",
    "int_to_roman",
    "int_to_words",
    "is_roman",
    "ordinal_suffix",
    "ordinal_to_int",
    "roman_to_int",
    "words_to_int",
]
