"""Group-by aggregations over extraction records.

Money values are handled as :class:`~decimal.Decimal` throughout, so sums and
means never accumulate binary floating-point error. Values can arrive as
numbers, numeric strings with thousands separators or currency symbols
(``"₹1,25,000.50"``, ``"$1,200"``), or accounting-style negatives such as
``"(450.00)"``. Anything that cannot be read as a finite number is skipped and
counted, not guessed at.

Records are plain mappings. Field paths use dots and may index into lists:
``totals.amount`` or ``items.0.price``.

Percentiles use linear interpolation between the two nearest ranks, which
matches the default method of NumPy and most spreadsheet tools.
"""
from __future__ import annotations

import logging
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import ROUND_FLOOR, ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any, Final, Literal

logger = logging.getLogger(__name__)

GroupBy = Literal["document_type", "month", "field"]
GROUP_BY_OPTIONS: Final[tuple[str, ...]] = ("document_type", "month", "field")
UNCLASSIFIED: Final[str] = "unclassified"
MISSING_GROUP: Final[str] = "(missing)"
DEFAULT_PERCENTILES: Final[tuple[float, ...]] = (25.0, 50.0, 75.0, 90.0)
_CURRENCY_CHARS: Final[frozenset[str]] = frozenset("$€£¥₹ \u00a0")
_NUMBER_RE: Final[re.Pattern[str]] = re.compile(r"\d+(?:\.\d+)?|\.\d+")
_MONTH_RE: Final[re.Pattern[str]] = re.compile(r"(\d{4})-(\d{2})(?:-(\d{2})(?:[T ].*)?)?")
_MONEY_QUANTUM: Final[Decimal] = Decimal("0.01")


@dataclass(frozen=True)
class GroupStats:
    """Statistics for one group.

    Attributes:
        key: Group label (document type, month ``YYYY-MM``, or field value).
        count: Records assigned to the group.
        values: Records in the group that had a usable numeric value.
        total: Sum of the values. Zero when there are none.
        mean: Arithmetic mean, or None when there are no values.
        minimum: Smallest value, or None.
        maximum: Largest value, or None.
        median: Median value, or None.
        percentiles: Mapping from ``"p<n>"`` to the requested percentile value.
    """

    key: str
    count: int
    values: int
    total: Decimal
    mean: Decimal | None
    minimum: Decimal | None
    maximum: Decimal | None
    median: Decimal | None
    percentiles: dict[str, Decimal] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready representation. Decimals are rendered as exact strings."""
        return {
            "key": self.key,
            "count": self.count,
            "values": self.values,
            "total": str(self.total),
            "mean": _dec_str(self.mean),
            "min": _dec_str(self.minimum),
            "max": _dec_str(self.maximum),
            "median": _dec_str(self.median),
            "percentiles": {name: str(value) for name, value in sorted(self.percentiles.items())},
        }


@dataclass(frozen=True)
class AggregationReport:
    """Result of :func:`aggregate`.

    Attributes:
        group_by: The grouping that was applied.
        value_path: Field that was aggregated, or None for count-only output.
        groups: Groups in a stable order (alphabetical, or chronological for months).
        records_total: Records given to the aggregation.
        records_grouped: Records that produced a group key.
        records_with_value: Records whose value was a usable number.
        skipped_missing: Records with no group key at all (e.g. no date).
        skipped_invalid: Records whose group key was present but unreadable.
    """

    group_by: str
    value_path: str | None
    groups: tuple[GroupStats, ...]
    records_total: int
    records_grouped: int
    records_with_value: int
    skipped_missing: int
    skipped_invalid: int

    def to_dict(self) -> dict[str, Any]:
        """JSON-ready representation of the whole report."""
        return {
            "group_by": self.group_by,
            "value_path": self.value_path,
            "records_total": self.records_total,
            "records_grouped": self.records_grouped,
            "records_with_value": self.records_with_value,
            "skipped_missing": self.skipped_missing,
            "skipped_invalid": self.skipped_invalid,
            "groups": [group.to_dict() for group in self.groups],
        }


def _dec_str(value: Decimal | None) -> str | None:
    return None if value is None else str(value)


def get_path(record: Mapping[str, Any], path: str) -> Any:
    """Look up a dotted path. Returns None when any segment is missing.

    List segments must be non-negative integers. Negative or out-of-range
    indices return None rather than raising.
    """
    current: Any = record
    for segment in path.split("."):
        if isinstance(current, Mapping):
            if segment not in current:
                return None
            current = current[segment]
        elif isinstance(current, list | tuple):
            if not segment.isdigit():
                return None
            index = int(segment)
            if index >= len(current):
                return None
            current = current[index]
        else:
            return None
    return current


def to_decimal(value: Any) -> Decimal | None:
    """Convert a value to a finite :class:`Decimal`, or return None.

    Booleans are rejected. Floats are converted through their shortest
    round-trip representation so ``0.1`` becomes exactly ``0.1``.
    """
    if value is None or isinstance(value, bool):
        return None
    result: Decimal | None
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, int):
        result = Decimal(value)
    elif isinstance(value, float):
        result = Decimal(repr(value)) if math.isfinite(value) else None
    elif isinstance(value, str):
        result = _parse_money_text(value)
    else:
        result = None
    if result is None or not result.is_finite():
        return None
    return result


def _parse_money_text(text: str) -> Decimal | None:
    """Parse ``"₹1,25,000.50"``, ``"$(1,200)"``-style and ``"-450"`` text into a Decimal."""
    cleaned = text.strip()
    negative = False
    if cleaned.startswith("(") and cleaned.endswith(")"):
        negative = True
        cleaned = cleaned[1:-1].strip()
    if cleaned.startswith("-"):
        negative = True
        cleaned = cleaned[1:].strip()
    elif cleaned.startswith("+"):
        cleaned = cleaned[1:].strip()
    cleaned = "".join(ch for ch in cleaned if ch != "," and ch not in _CURRENCY_CHARS)
    if not _NUMBER_RE.fullmatch(cleaned):
        return None
    try:
        number = Decimal(cleaned)
    except InvalidOperation:
        return None
    return -number if negative else number


def parse_month(value: Any) -> str:
    """Return the ``YYYY-MM`` key for a date, datetime or ISO-like string.

    Accepted strings: ``2025-03``, ``2025-03-14``, and datetimes such as
    ``2025-03-14T10:22:00+05:30``.

    Raises:
        ValueError: If the value is not a recognised date or month.
    """
    if isinstance(value, datetime | date):
        return f"{value.year:04d}-{value.month:02d}"
    if not isinstance(value, str):
        raise ValueError(f"cannot read a month from {type(value).__name__}")
    match = _MONTH_RE.fullmatch(value.strip())
    if match is None:
        raise ValueError(f"unrecognised date {value!r}")
    year, month, day = int(match.group(1)), int(match.group(2)), match.group(3)
    if not 1 <= month <= 12:
        raise ValueError(f"month out of range in {value!r}")
    if day is not None:
        date(year, month, int(day))
    return f"{year:04d}-{month:02d}"


def percentile(sorted_values: Sequence[Decimal], pct: float) -> Decimal:
    """Interpolated percentile of an already sorted, non-empty sequence.

    Raises:
        ValueError: If the sequence is empty or ``pct`` is outside 0-100.
    """
    if not sorted_values:
        raise ValueError("percentile requires at least one value")
    if not 0 <= pct <= 100:
        raise ValueError("percentile must be between 0 and 100")
    count = len(sorted_values)
    if count == 1:
        return sorted_values[0]
    rank = Decimal(repr(float(pct))) / Decimal(100) * (count - 1)
    lower = int(rank.to_integral_value(rounding=ROUND_FLOOR))
    upper = min(lower + 1, count - 1)
    fraction = rank - lower
    low_value = sorted_values[lower]
    return low_value + (sorted_values[upper] - low_value) * fraction


def summarize_values(values: Sequence[Decimal], percentiles: Sequence[float] = DEFAULT_PERCENTILES) -> dict[str, Any]:
    """Compute count, total, mean, extremes, median and percentiles for values."""
    ordered = sorted(values)
    total = sum(ordered, Decimal(0))
    if not ordered:
        return {
            "values": 0,
            "total": total,
            "mean": None,
            "minimum": None,
            "maximum": None,
            "median": None,
            "percentiles": {},
        }
    return {
        "values": len(ordered),
        "total": total,
        "mean": total / Decimal(len(ordered)),
        "minimum": ordered[0],
        "maximum": ordered[-1],
        "median": percentile(ordered, 50),
        "percentiles": {f"p{_pct_label(p)}": percentile(ordered, p) for p in percentiles},
    }


def _pct_label(pct: float) -> str:
    return str(int(pct)) if float(pct).is_integer() else str(pct).replace(".", "_")


def extract_values(records: Sequence[Mapping[str, Any]], value_path: str) -> tuple[list[tuple[int, Decimal]], int]:
    """Pull numeric values from records.

    Returns:
        ``(pairs, skipped)`` where each pair is ``(record_index, value)``, and
        ``skipped`` counts records whose value was absent or not numeric.
    """
    pairs: list[tuple[int, Decimal]] = []
    skipped = 0
    for index, record in enumerate(records):
        number = to_decimal(get_path(record, value_path))
        if number is None:
            skipped += 1
        else:
            pairs.append((index, number))
    return pairs, skipped


def _group_key_fn(
    group_by: str,
    *,
    date_path: str,
    type_path: str,
    group_path: str | None,
) -> Callable[[Mapping[str, Any]], str]:
    if group_by == "document_type":
        def by_type(record: Mapping[str, Any]) -> str:
            value = get_path(record, type_path)
            return str(value).strip() if value not in (None, "") else UNCLASSIFIED

        return by_type
    if group_by == "month":
        def by_month(record: Mapping[str, Any]) -> str:
            return parse_month(get_path(record, date_path))

        return by_month
    if group_by == "field":
        if not group_path:
            raise ValueError("group_path is required when group_by is 'field'")

        def by_field(record: Mapping[str, Any]) -> str:
            value = get_path(record, group_path)
            return MISSING_GROUP if value in (None, "") else str(value)

        return by_field
    raise ValueError(f"group_by must be one of: {', '.join(GROUP_BY_OPTIONS)}")


def aggregate(
    records: Sequence[Mapping[str, Any]],
    *,
    group_by: GroupBy = "document_type",
    value_path: str | None = None,
    date_path: str = "created_at",
    type_path: str = "document_type",
    group_path: str | None = None,
    percentiles: Sequence[float] = DEFAULT_PERCENTILES,
) -> AggregationReport:
    """Group records and compute statistics for each group.

    Args:
        records: Records to aggregate.
        group_by: ``document_type``, ``month`` or ``field``.
        value_path: Dotted path to the numeric field. Omit for counts only.
        date_path: Dotted path to the date used when grouping by month.
        type_path: Dotted path to the document type.
        group_path: Dotted path used when grouping by an arbitrary field.
        percentiles: Percentiles to compute, each between 0 and 100.

    Raises:
        ValueError: For an unknown grouping, a missing group path, or an
            out-of-range percentile.
    """
    for pct in percentiles:
        if not 0 <= pct <= 100:
            raise ValueError("percentiles must be between 0 and 100")
    key_of = _group_key_fn(group_by, date_path=date_path, type_path=type_path, group_path=group_path)
    buckets: dict[str, list[Decimal]] = {}
    counts: dict[str, int] = {}
    skipped_missing = 0
    skipped_invalid = 0
    grouped = 0
    for record in records:
        try:
            key = key_of(record)
        except ValueError:
            if group_by == "month" and get_path(record, date_path) in (None, ""):
                skipped_missing += 1
            else:
                skipped_invalid += 1
            continue
        grouped += 1
        counts[key] = counts.get(key, 0) + 1
        bucket = buckets.setdefault(key, [])
        if value_path is not None:
            number = to_decimal(get_path(record, value_path))
            if number is not None:
                bucket.append(number)

    groups: list[GroupStats] = []
    for key in sorted(counts):
        stats = summarize_values(buckets.get(key, []), percentiles)
        groups.append(
            GroupStats(
                key=key,
                count=counts[key],
                values=stats["values"],
                total=stats["total"],
                mean=stats["mean"],
                minimum=stats["minimum"],
                maximum=stats["maximum"],
                median=stats["median"],
                percentiles=stats["percentiles"],
            )
        )
    with_value = sum(group.values for group in groups)
    logger.debug("aggregated %d record(s) into %d group(s)", len(records), len(groups))
    return AggregationReport(
        group_by=group_by,
        value_path=value_path,
        groups=tuple(groups),
        records_total=len(records),
        records_grouped=grouped,
        records_with_value=with_value,
        skipped_missing=skipped_missing,
        skipped_invalid=skipped_invalid,
    )


def format_money(value: Decimal | None) -> str | None:
    """Round a monetary amount to two places for display, with half-up rounding."""
    if value is None:
        return None
    try:
        return str(value.quantize(_MONEY_QUANTUM, rounding=ROUND_HALF_UP))
    except InvalidOperation:
        return str(value)
