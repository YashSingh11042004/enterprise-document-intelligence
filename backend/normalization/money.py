"""Parse, validate, combine and format monetary amounts with exact Decimal arithmetic.

Supported input shapes (all may be combined):

* Currency symbols (``$``, ``€``, ``£``, ``₹``, ``¥``, ``US$``, ``A$``) and words
  (``Rs.``, ``Rupees``, ``Dollars``).
* ISO 4217 codes before or after the number (``USD 1,200.00``, ``1,200 INR``).
* Western grouping (``1,234,567.89``) and Indian lakh/crore grouping
  (``1,23,45,678.90``).
* Negatives written as a leading sign, a trailing minus, or accounting
  parentheses (``(1,234.50)``, ``$(1,234.50)``).

Amounts are always returned as :class:`decimal.Decimal`, never ``float``.
"""
from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal

logger = logging.getLogger(__name__)

KNOWN_CURRENCIES: frozenset[str] = frozenset(
    {
        "AED", "AUD", "BHD", "BRL", "CAD", "CHF", "CNY", "EUR", "GBP", "HKD",
        "INR", "JPY", "KRW", "KWD", "MXN", "MYR", "NOK", "NZD", "RUB", "SAR",
        "SEK", "SGD", "THB", "TRY", "USD", "VND", "ZAR",
    }
)

# Symbols are matched longest first so that "US$" wins over "$".
CURRENCY_SYMBOLS: dict[str, str] = {
    "US$": "USD",
    "A$": "AUD",
    "C$": "CAD",
    "S$": "SGD",
    "HK$": "HKD",
    "R$": "BRL",
    "$": "USD",
    "\u20ac": "EUR",
    "\u00a3": "GBP",
    "\u20b9": "INR",
    "\u00a5": "JPY",
    "\u20a9": "KRW",
    "\u20ba": "TRY",
    "\u20bd": "RUB",
}

CURRENCY_WORDS: dict[str, str] = {
    "rs": "INR",
    "rupee": "INR",
    "rupees": "INR",
    "dollar": "USD",
    "dollars": "USD",
    "euro": "EUR",
    "euros": "EUR",
}

# Currencies whose ISO 4217 minor unit is not two decimal places.
MINOR_UNITS: dict[str, int] = {"JPY": 0, "KRW": 0, "VND": 0, "BHD": 3, "KWD": 3}

_CURRENCY_TOKEN_RE = re.compile(
    r"(?<![A-Za-z])(?:[A-Za-z]{3}|Rs|Rupees?|Dollars?|Euros?)\.?(?![A-Za-z])",
    re.IGNORECASE,
)
_DIGITS_RE = re.compile(r"\+?\d[\d,]*(?:\.\d+)?")


class MoneyParseError(ValueError):
    """Raised when a string is not a monetary amount that can be read safely."""


class CurrencyMismatchError(ValueError):
    """Raised when money in different currencies is combined."""


def resolve_currency_code(token: str) -> str | None:
    """Return the ISO 4217 code for a symbol, word or code, or None if unknown.

    ``"usd"``, ``"US$"``, ``"$"``, ``"Rs."`` and ``"rupees"`` all map to a code.
    """
    if not isinstance(token, str):
        raise TypeError(f"expected str, got {type(token).__name__}")
    text = token.strip()
    if not text:
        return None
    if text in CURRENCY_SYMBOLS:
        return CURRENCY_SYMBOLS[text]
    upper = text.upper()
    if upper in KNOWN_CURRENCIES:
        return upper
    return CURRENCY_WORDS.get(text.lower().rstrip(".").strip())


def _validate_grouping(whole: str) -> None:
    """Check that a comma-grouped integer part follows western or Indian grouping."""
    groups = whole.split(",")
    first, rest = groups[0], groups[1:]
    if any(not group for group in groups):
        raise MoneyParseError(f"empty digit group in {whole!r}")
    western = 1 <= len(first) <= 3 and all(len(group) == 3 for group in rest)
    indian = (
        1 <= len(first) <= 2
        and len(rest) >= 1
        and all(len(group) == 2 for group in rest[:-1])
        and len(rest[-1]) == 3
    )
    if not (western or indian):
        raise MoneyParseError(f"invalid digit grouping in {whole!r}")


def _parse_digits(compact: str) -> Decimal:
    """Parse a whitespace-free numeric string with optional grouping and decimals."""
    if not compact:
        raise MoneyParseError("no amount digits found")
    if not _DIGITS_RE.fullmatch(compact):
        raise MoneyParseError(f"invalid amount: {compact!r}")
    whole, dot, fraction = compact.partition(".")
    if "," in whole:
        _validate_grouping(whole)
    digits = whole.replace(",", "").lstrip("+")
    return Decimal(digits + dot + fraction)


def _extract_currency(raw: str) -> tuple[str, str | None]:
    """Remove currency markers from ``raw`` and return the remainder and the code."""
    found: set[str] = set()
    working = raw
    for symbol in sorted(CURRENCY_SYMBOLS, key=len, reverse=True):
        if symbol in working:
            found.add(CURRENCY_SYMBOLS[symbol])
            working = working.replace(symbol, " ")

    def _replace(match: re.Match[str]) -> str:
        token = match.group(0)
        code = resolve_currency_code(token)
        if code is None:
            raise MoneyParseError(f"unrecognized currency or word: {token!r}")
        found.add(code)
        return " "

    working = _CURRENCY_TOKEN_RE.sub(_replace, working)
    if len(found) > 1:
        raise MoneyParseError(f"multiple currencies in one amount: {sorted(found)}")
    return working, (found.pop() if found else None)


def _split_money(text: str) -> tuple[Decimal, str | None]:
    """Return ``(amount, currency_or_none)`` for a raw money string."""
    if not isinstance(text, str):
        raise TypeError(f"expected str, got {type(text).__name__}")
    raw = unicodedata.normalize("NFKC", text).replace("\u2212", "-").strip()
    if not raw:
        raise MoneyParseError("empty money value")

    negative = False
    if "(" in raw or ")" in raw:
        if raw.count("(") != 1 or raw.count(")") != 1 or raw.index(")") < raw.index("("):
            raise MoneyParseError(f"unbalanced parentheses in {text!r}")
        negative = True
        raw = raw.replace("(", " ").replace(")", " ")

    working, currency = _extract_currency(raw)
    working = working.strip()
    if working.endswith("-"):
        if negative:
            raise MoneyParseError(f"double negative in {text!r}")
        negative = True
        working = working[:-1].strip()
    if working.startswith("-"):
        if negative:
            raise MoneyParseError(f"double negative in {text!r}")
        negative = True
        working = working[1:].strip()
    elif working.startswith("+"):
        working = working[1:].strip()

    amount = _parse_digits(re.sub(r"\s+", "", working))
    return (-amount if negative else amount), currency


@dataclass(frozen=True)
class Money:
    """An amount of money in one currency.

    Attributes:
        amount: Exact decimal amount. Negative values are allowed.
        currency: Uppercase ISO 4217 code that is in :data:`KNOWN_CURRENCIES`.
    """

    amount: Decimal
    currency: str

    def __post_init__(self) -> None:
        if not isinstance(self.amount, Decimal):
            raise TypeError("Money.amount must be a Decimal")
        if not self.amount.is_finite():
            raise ValueError("Money.amount must be finite")
        if not isinstance(self.currency, str) or not re.fullmatch(r"[A-Z]{3}", self.currency):
            raise ValueError(f"currency must be an uppercase ISO 4217 code, got {self.currency!r}")
        if self.currency not in KNOWN_CURRENCIES:
            raise ValueError(f"unsupported currency: {self.currency}")

    @property
    def is_negative(self) -> bool:
        """True when the amount is below zero."""
        return self.amount < 0

    def _require_same_currency(self, other: Money) -> None:
        if self.currency != other.currency:
            raise CurrencyMismatchError(
                f"cannot combine {self.currency} with {other.currency}"
            )

    def __add__(self, other: object) -> Money:
        if not isinstance(other, Money):
            return NotImplemented
        self._require_same_currency(other)
        return Money(self.amount + other.amount, self.currency)

    def __sub__(self, other: object) -> Money:
        if not isinstance(other, Money):
            return NotImplemented
        self._require_same_currency(other)
        return Money(self.amount - other.amount, self.currency)

    def __neg__(self) -> Money:
        return Money(-self.amount, self.currency)

    def rounded(self) -> Money:
        """Round half-up to the currency's minor unit (two places unless overridden)."""
        places = MINOR_UNITS.get(self.currency, 2)
        quantum = Decimal(1).scaleb(-places)
        return Money(self.amount.quantize(quantum, rounding=ROUND_HALF_UP), self.currency)

    def __str__(self) -> str:
        return format_money(self)


def parse_money(text: str, *, default_currency: str | None = None) -> Money:
    """Parse a money string into a :class:`Money` value.

    Args:
        text: The raw string, for example ``"₹1,23,45,678.90"`` or ``"(1,250.00) USD"``.
        default_currency: Currency to use when the string has no symbol or code.

    Raises:
        TypeError: If ``text`` is not a string.
        MoneyParseError: If the string is empty, has unknown markers, mixed
            currencies, malformed grouping, or no currency can be determined.
    """
    amount, currency = _split_money(text)
    if currency is None:
        if default_currency is None:
            raise MoneyParseError(f"no currency found in {text!r} and no default given")
        fallback = resolve_currency_code(default_currency)
        if fallback is None:
            raise MoneyParseError(f"unknown default currency: {default_currency!r}")
        currency = fallback
    return Money(amount, currency)


def parse_amount(text: str) -> Decimal:
    """Parse the numeric value of a money-like string, ignoring any currency."""
    amount, _ = _split_money(text)
    return amount


def sum_by_currency(values: Iterable[Money]) -> dict[str, Decimal]:
    """Total a collection of money values per currency.

    Returns a dictionary sorted by currency code. An empty input gives ``{}``.

    Raises:
        TypeError: If an element is not a :class:`Money`.
    """
    totals: dict[str, Decimal] = {}
    for value in values:
        if not isinstance(value, Money):
            raise TypeError(f"expected Money, got {type(value).__name__}")
        totals[value.currency] = totals.get(value.currency, Decimal("0")) + value.amount
    return dict(sorted(totals.items()))


def total_money(values: Iterable[Money]) -> Money:
    """Sum money values that share a single currency.

    Raises:
        ValueError: If the input is empty.
        CurrencyMismatchError: If the values use more than one currency.
    """
    items = list(values)
    if not items:
        raise ValueError("cannot total an empty collection")
    totals = sum_by_currency(items)
    if len(totals) > 1:
        raise CurrencyMismatchError(f"mixed currencies: {sorted(totals)}")
    currency, amount = next(iter(totals.items()))
    return Money(amount, currency)


def group_integer_digits(digits: str, grouping: str = "western") -> str:
    """Insert thousands separators into a string of digits.

    Args:
        digits: Non-negative integer digits without separators.
        grouping: ``"western"`` for groups of three, or ``"indian"`` for a final
            group of three followed by groups of two (lakh and crore style).

    Raises:
        ValueError: If ``digits`` is not numeric or ``grouping`` is unknown.
    """
    if not digits.isdigit():
        raise ValueError(f"expected digits, got {digits!r}")
    if grouping not in ("western", "indian"):
        raise ValueError(f"unknown grouping: {grouping!r}")
    if len(digits) <= 3:
        return digits
    head, tail = digits[:-3], digits[-3:]
    if grouping == "indian":
        pieces: list[str] = []
        while len(head) > 2:
            pieces.insert(0, head[-2:])
            head = head[:-2]
        if head:
            pieces.insert(0, head)
    else:
        pieces = []
        while len(head) > 3:
            pieces.insert(0, head[-3:])
            head = head[:-3]
        if head:
            pieces.insert(0, head)
    return ",".join(pieces + [tail])


def format_amount(amount: Decimal, *, grouping: str = "western", places: int = 2) -> str:
    """Render a Decimal with grouping separators and a fixed number of decimals."""
    if not isinstance(amount, Decimal):
        raise TypeError("format_amount expects a Decimal")
    if not amount.is_finite():
        raise ValueError("amount must be finite")
    if places < 0:
        raise ValueError("places must be non-negative")
    quantum = Decimal(1).scaleb(-places)
    rounded = abs(amount).quantize(quantum, rounding=ROUND_HALF_UP)
    text = format(rounded, "f")
    whole, _, fraction = text.partition(".")
    body = group_integer_digits(whole, grouping)
    if places:
        body += "." + fraction
    sign = "-" if amount < 0 and rounded != 0 else ""
    return sign + body


def format_indian(amount: Decimal, *, places: int = 2) -> str:
    """Format with Indian lakh and crore grouping, for example ``1,23,45,678.90``."""
    return format_amount(amount, grouping="indian", places=places)


def format_western(amount: Decimal, *, places: int = 2) -> str:
    """Format with western thousands grouping, for example ``12,345,678.90``."""
    return format_amount(amount, grouping="western", places=places)


def format_money(money: Money, *, grouping: str = "western") -> str:
    """Render a :class:`Money` as ``"INR 1,23,45,678.90"`` style text."""
    if not isinstance(money, Money):
        raise TypeError("format_money expects a Money instance")
    places = MINOR_UNITS.get(money.currency, 2)
    return f"{money.currency} {format_amount(money.amount, grouping=grouping, places=places)}"


__all__ = [
    "CURRENCY_SYMBOLS",
    "CURRENCY_WORDS",
    "CurrencyMismatchError",
    "KNOWN_CURRENCIES",
    "MINOR_UNITS",
    "Money",
    "MoneyParseError",
    "format_amount",
    "format_indian",
    "format_money",
    "format_western",
    "group_integer_digits",
    "parse_amount",
    "parse_money",
    "resolve_currency_code",
    "sum_by_currency",
    "total_money",
]
