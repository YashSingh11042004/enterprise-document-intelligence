"""Time-series helpers: month-over-month change, moving averages and trend direction.

Series are lists of ``(month, value)`` pairs where ``month`` is ``YYYY-MM``.
Values are :class:`~decimal.Decimal`, so percentage changes are exact.

Month-over-month changes are computed only between adjacent calendar months.
If a month is absent, the following month has no previous value and its change
is reported as None. Call :func:`fill_missing_months` first when absent months
should count as zero.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Final, Literal

MONTH_PATTERN: Final[re.Pattern[str]] = re.compile(r"(\d{4})-(\d{2})")
DEFAULT_FLAT_BAND: Final[float] = 0.02
PERCENT_QUANTUM: Final[Decimal] = Decimal("0.01")

Direction = Literal["up", "down", "flat", "insufficient"]


@dataclass(frozen=True)
class MonthChange:
    """One month's value together with its change from the previous month.

    Attributes:
        month: ``YYYY-MM``.
        value: The month's value.
        previous: The immediately preceding month's value, or None.
        change: ``value - previous``, or None when there is no previous value.
        pct_change: Percentage change, or None when undefined (no previous
            value, or a previous value of zero).
    """

    month: str
    value: Decimal
    previous: Decimal | None
    change: Decimal | None
    pct_change: Decimal | None


def month_ordinal(month: str) -> int:
    """Map ``YYYY-MM`` onto a consecutive integer, so adjacent months differ by one.

    Raises:
        ValueError: If the string is not a valid ``YYYY-MM`` month.
    """
    match = MONTH_PATTERN.fullmatch(month)
    if match is None:
        raise ValueError(f"expected YYYY-MM, got {month!r}")
    year, mon = int(match.group(1)), int(match.group(2))
    if not 1 <= mon <= 12:
        raise ValueError(f"month out of range in {month!r}")
    return year * 12 + (mon - 1)


def month_from_ordinal(ordinal: int) -> str:
    """Inverse of :func:`month_ordinal`."""
    year, offset = divmod(ordinal, 12)
    return f"{year:04d}-{offset + 1:02d}"


def _sorted_unique(series: Iterable[tuple[str, Decimal]]) -> list[tuple[str, Decimal]]:
    ordered = sorted(((month, value) for month, value in series), key=lambda item: month_ordinal(item[0]))
    seen: set[str] = set()
    for month, _ in ordered:
        if month in seen:
            raise ValueError(f"duplicate month {month!r} in series")
        seen.add(month)
    return ordered


def fill_missing_months(
    series: Iterable[tuple[str, Decimal]],
    *,
    fill: Decimal = Decimal(0),
) -> list[tuple[str, Decimal]]:
    """Return a contiguous series from the first to the last month.

    Months with no entry receive ``fill``. An empty input gives an empty output.

    Raises:
        ValueError: If a month is malformed or appears twice.
    """
    ordered = _sorted_unique(series)
    if not ordered:
        return []
    lookup = dict(ordered)
    first = month_ordinal(ordered[0][0])
    last = month_ordinal(ordered[-1][0])
    return [
        (month_from_ordinal(ordinal), lookup.get(month_from_ordinal(ordinal), fill))
        for ordinal in range(first, last + 1)
    ]


def month_over_month(series: Iterable[tuple[str, Decimal]]) -> list[MonthChange]:
    """Compute change against the adjacent earlier month for every entry.

    Percentage change is ``change / previous * 100``, rounded to two places.
    It is undefined when the previous value is zero.
    """
    ordered = _sorted_unique(series)
    changes: list[MonthChange] = []
    previous_month: int | None = None
    previous_value: Decimal | None = None
    for month, value in ordered:
        ordinal = month_ordinal(month)
        has_adjacent_previous = previous_value is not None and previous_month == ordinal - 1
        if has_adjacent_previous and previous_value is not None:
            change = value - previous_value
            pct = None
            if previous_value != 0:
                pct = (change / previous_value * Decimal(100)).quantize(PERCENT_QUANTUM, rounding=ROUND_HALF_UP)
            changes.append(MonthChange(month, value, previous_value, change, pct))
        else:
            changes.append(MonthChange(month, value, None, None, None))
        previous_month = ordinal
        previous_value = value
    return changes


def simple_moving_average(values: Sequence[Decimal], window: int) -> list[Decimal | None]:
    """Trailing average over ``window`` points.

    The first ``window - 1`` positions are None because there is not yet a full
    window. The output has the same length as the input.

    Raises:
        ValueError: If ``window`` is less than 1.
    """
    if window < 1:
        raise ValueError("window must be at least 1")
    averages: list[Decimal | None] = []
    running = Decimal(0)
    for index, value in enumerate(values):
        running += value
        if index >= window:
            running -= values[index - window]
        if index + 1 < window:
            averages.append(None)
        else:
            averages.append(running / Decimal(window))
    return averages


def least_squares_slope(values: Sequence[float]) -> float:
    """Slope of the least-squares line through ``(0, v0), (1, v1), ...``.

    Raises:
        ValueError: If fewer than two values are given.
    """
    n = len(values)
    if n < 2:
        raise ValueError("at least two values are required for a slope")
    mean_x = (n - 1) / 2
    mean_y = sum(values) / n
    numerator = sum((x - mean_x) * (y - mean_y) for x, y in enumerate(values))
    denominator = sum((x - mean_x) ** 2 for x in range(n))
    return numerator / denominator


def classify_trend(values: Sequence[float], *, flat_band: float = DEFAULT_FLAT_BAND) -> Direction:
    """Label a series as ``up``, ``down`` or ``flat``.

    The slope is compared with the series mean. A relative slope within
    ``flat_band`` (default 2% per step) counts as flat. When the mean is zero,
    the absolute slope is compared instead.

    Returns ``insufficient`` for fewer than two points.
    """
    if len(values) < 2:
        return "insufficient"
    slope = least_squares_slope(values)
    mean = sum(values) / len(values)
    relative = slope / abs(mean) if mean != 0 else slope
    if abs(relative) <= flat_band:
        return "flat"
    return "up" if slope > 0 else "down"
