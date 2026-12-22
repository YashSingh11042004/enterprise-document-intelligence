"""Map raw extraction output onto a canonical schema.

Matching works in two passes over the raw keys:

1. Exact match. The key, after :func:`normalize_key`, equals the normalized field
   name or one of its aliases.
2. Fuzzy match. Otherwise :mod:`difflib` finds the closest normalized key whose
   similarity ratio is at least ``fuzzy_cutoff``.

Exact matches are assigned before fuzzy ones. Among fuzzy matches the higher ratio
wins, and ties go to the key that appeared first. If two raw keys target the same
field, only the first one is used and the other is reported as unmapped. Blank
values (``None``, empty or whitespace-only strings) never claim a field, so a later
key with a real value can still fill it.

After matching, each value goes through the field's normalizer. A normalizer that
fails leaves the raw value in place and records a conversion error.
"""
from __future__ import annotations

import difflib
import logging
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any

from ..normalization.dates import AmbiguityPolicy, parse_date
from ..normalization.money import Money, parse_amount, parse_money
from ..normalization.text import collapse_whitespace, normalize_unicode
from ..validation.rules import is_email_valid, to_e164
from .registry import DocumentSchema, FieldSpec, FieldType, Normalizer, normalize_key

logger = logging.getLogger(__name__)

DEFAULT_FUZZY_CUTOFF = 0.8
MATCH_EXACT = "exact"
MATCH_FUZZY = "fuzzy"


@dataclass(frozen=True)
class FieldMatch:
    """How a raw key was attached to a schema field.

    Attributes:
        field: Canonical field name.
        source_key: The raw key that supplied the value.
        method: ``"exact"`` or ``"fuzzy"``.
        score: 1.0 for exact matches, otherwise the similarity ratio.
    """

    field: str
    source_key: str
    method: str
    score: float


@dataclass
class MappingResult:
    """Everything the mapper learned about one raw record.

    Attributes:
        schema: Name of the schema the record was mapped onto.
        values: Normalized values by canonical field name.
        matches: How each field was matched.
        unmapped_keys: Non-blank raw keys that did not fill any field.
        missing_required: Required fields with no usable value.
        conversion_errors: Normalizer failure messages by field name. The raw value is
            kept in ``values`` for these fields.
    """

    schema: str
    values: dict[str, Any] = field(default_factory=dict)
    matches: dict[str, FieldMatch] = field(default_factory=dict)
    unmapped_keys: tuple[str, ...] = ()
    missing_required: tuple[str, ...] = ()
    conversion_errors: dict[str, str] = field(default_factory=dict)

    @property
    def is_complete(self) -> bool:
        """True when no required field is missing and no value failed to convert."""
        return not self.missing_required and not self.conversion_errors


def _is_blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _normalize_text(value: Any) -> str:
    """Unicode-normalize and collapse whitespace. Numbers are stringified."""
    if isinstance(value, bool):
        raise ValueError("expected text, got a boolean")
    if isinstance(value, (int, Decimal)):
        value = str(value)
    if not isinstance(value, str):
        raise ValueError(f"expected text, got {type(value).__name__}")
    return collapse_whitespace(normalize_unicode(value))


def _to_number(value: Any) -> Decimal:
    """Parse a number, accepting thousands separators and Indian grouping."""
    if isinstance(value, bool):
        raise ValueError("expected a number, got a boolean")
    if isinstance(value, Decimal):
        return value
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, str):
        return parse_amount(value)
    raise ValueError(f"expected a number, got {type(value).__name__}")


def _to_email(value: Any) -> str:
    text = _normalize_text(value).lower()
    if not is_email_valid(text):
        raise ValueError(f"not an email address: {text!r}")
    return text


def _to_phone(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("phone numbers must be text")
    return to_e164(value)


def _to_percent(value: Any) -> Decimal:
    if isinstance(value, bool):
        raise ValueError("expected a percentage, got a boolean")
    text = str(value).strip().rstrip("%").strip().replace(",", "")
    try:
        percent = Decimal(text)
    except InvalidOperation as exc:
        raise ValueError(f"not a percentage: {value!r}") from exc
    if not percent.is_finite() or not Decimal("0") <= percent <= Decimal("100"):
        raise ValueError(f"percentage {value!r} is outside 0..100")
    return percent


def enum_normalizer(choices: tuple[str, ...]) -> Normalizer:
    """Return a normalizer that matches text to ``choices``, ignoring case.

    Spaces and hyphens in the input become underscores, so ``"Fixed Deposit"``
    matches the choice ``"fixed_deposit"``.
    """
    canonical = {choice.lower(): choice for choice in choices}

    def normalize(value: Any) -> str:
        if not isinstance(value, str):
            raise ValueError(f"expected text for an enum, got {type(value).__name__}")
        key = re.sub(r"[\s\-]+", "_", value.strip().lower())
        if key in canonical:
            return canonical[key]
        raise ValueError(f"{value!r} is not one of: {', '.join(choices)}")

    return normalize


class SchemaMapper:
    """Maps dictionaries of raw extracted values onto one :class:`DocumentSchema`.

    Args:
        schema: The canonical schema to map onto.
        fuzzy_cutoff: Minimum similarity ratio (0 < cutoff <= 1) for fuzzy matches.
        date_policy: How ambiguous numeric dates are read by the default date
            normalizer.
        default_currency: Currency assumed for money values that carry no symbol.
        two_digit_pivot: Pivot year used for two-digit years in dates.
    """

    def __init__(
        self,
        schema: DocumentSchema,
        *,
        fuzzy_cutoff: float = DEFAULT_FUZZY_CUTOFF,
        date_policy: AmbiguityPolicy | str = AmbiguityPolicy.RAISE,
        default_currency: str | None = None,
        two_digit_pivot: int = 50,
    ) -> None:
        if not isinstance(schema, DocumentSchema):
            raise TypeError("SchemaMapper expects a DocumentSchema")
        if not 0.0 < fuzzy_cutoff <= 1.0:
            raise ValueError("fuzzy_cutoff must be in the interval (0, 1]")
        self._schema = schema
        self._cutoff = fuzzy_cutoff
        self._date_policy = AmbiguityPolicy(date_policy) if isinstance(date_policy, str) else date_policy
        self._default_currency = default_currency
        self._pivot = two_digit_pivot
        self._key_index = schema.key_index()
        self._keys = sorted(self._key_index)
        self._normalizers: dict[str, Normalizer] = {
            spec.name: spec.normalizer or self._default_normalizer(spec) for spec in schema.fields
        }

    @property
    def schema(self) -> DocumentSchema:
        """The schema this mapper targets."""
        return self._schema

    def _default_normalizer(self, spec: FieldSpec) -> Normalizer:
        """Pick the built-in normalizer for a field's type."""
        kind = spec.type
        normalizers: dict[FieldType, Callable[[Any], Any]] = {
            FieldType.STRING: _normalize_text,
            FieldType.DATE: lambda value: parse_date(
                value, ambiguous=self._date_policy, two_digit_pivot=self._pivot
            ),
            FieldType.MONEY: self._to_money,
            FieldType.NUMBER: _to_number,
            FieldType.EMAIL: _to_email,
            FieldType.PHONE: _to_phone,
            FieldType.PERCENT: _to_percent,
        }
        if kind is FieldType.ENUM:
            return enum_normalizer(spec.choices)
        return normalizers[kind]

    def _to_money(self, value: Any) -> Money:
        """Money from text (with or without a symbol), or from a plain number."""
        if isinstance(value, Money):
            return value
        if isinstance(value, str):
            return parse_money(value, default_currency=self._default_currency)
        if isinstance(value, (int, Decimal)) and not isinstance(value, bool):
            if self._default_currency is None:
                raise ValueError("a bare number needs a default currency")
            return parse_money(f"{value}", default_currency=self._default_currency)
        raise ValueError(f"cannot read money from {type(value).__name__}")

    def _rank(self, raw: Mapping[Any, Any]) -> list[tuple[str, str, str, float, Any]]:
        """Return candidate matches ordered by priority: exact first, then fuzzy score."""
        candidates: list[tuple[int, float, int, Any, str, str, float]] = []
        for position, key in enumerate(raw):
            if not isinstance(key, str):
                continue
            normalized = normalize_key(key)
            if not normalized:
                continue
            if normalized in self._key_index:
                candidates.append((0, -1.0, position, key, self._key_index[normalized], MATCH_EXACT, 1.0))
                continue
            close = difflib.get_close_matches(normalized, self._keys, n=1, cutoff=self._cutoff)
            if close:
                ratio = difflib.SequenceMatcher(None, normalized, close[0]).ratio()
                candidates.append((1, -ratio, position, key, self._key_index[close[0]], MATCH_FUZZY, ratio))
        candidates.sort(key=lambda item: (item[0], item[1], item[2]))
        return [(key, name, method, score, position) for _, _, position, key, name, method, score in candidates]

    def map(self, raw: Mapping[Any, Any]) -> MappingResult:
        """Map one record.

        Raises:
            TypeError: If ``raw`` is not a mapping.
        """
        if not isinstance(raw, Mapping):
            raise TypeError(f"raw record must be a mapping, got {type(raw).__name__}")
        result = MappingResult(schema=self._schema.name)
        claimed: set[Any] = set()

        for key, name, method, score, _position in self._rank(raw):
            value = raw[key]
            if _is_blank(value) or name in result.matches:
                continue
            result.matches[name] = FieldMatch(
                field=name,
                source_key=str(key),
                method=method,
                score=round(score, 4),
            )
            claimed.add(key)
            try:
                result.values[name] = self._normalizers[name](value)
            except (ValueError, TypeError, ArithmeticError) as exc:
                logger.debug("normalizing %s from %r failed: %s", name, key, exc)
                result.values[name] = value
                result.conversion_errors[name] = str(exc)

        result.unmapped_keys = tuple(
            str(key) for key in raw if key not in claimed and not _is_blank(raw[key])
        )
        result.missing_required = tuple(
            spec.name for spec in self._schema.required_fields if spec.name not in result.values
        )
        return result


__all__ = [
    "DEFAULT_FUZZY_CUTOFF",
    "FieldMatch",
    "MATCH_EXACT",
    "MATCH_FUZZY",
    "MappingResult",
    "SchemaMapper",
    "enum_normalizer",
]
