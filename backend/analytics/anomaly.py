"""Outlier detection for numeric series.

Three methods are provided. Choose by the shape of the data:

* ``zscore``: flags values more than ``threshold`` sample standard deviations
  from the mean. Simple, but the mean and standard deviation are themselves
  pulled by the outliers, so it can miss them in small or noisy series.
* ``iqr``: Tukey fences at ``Q1 - k*IQR`` and ``Q3 + k*IQR``. Robust to
  extreme values and a sensible default for invoice totals and similar data.
* ``mad``: modified z-score based on the median absolute deviation. The most
  robust of the three. It falls back to the mean absolute deviation when the
  MAD is zero, which happens when most values are identical.

Every outlier carries an explanation string suitable for showing to a user.
Non-finite values (NaN, infinity) and ``None`` are skipped and counted rather
than poisoning the statistics.
"""
from __future__ import annotations

import logging
import math
import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Final, Literal

logger = logging.getLogger(__name__)

Method = Literal["zscore", "iqr", "mad"]
METHODS: Final[tuple[str, ...]] = ("zscore", "iqr", "mad")
MIN_POINTS_ZSCORE: Final[int] = 5
MIN_POINTS_IQR: Final[int] = 4
MIN_POINTS_MAD: Final[int] = 5
MAD_CONSISTENCY: Final[float] = 0.6745
MEAN_AD_CONSISTENCY: Final[float] = 1.253314


@dataclass(frozen=True)
class Outlier:
    """A value flagged as unusual.

    Attributes:
        index: Position of the value in the original input sequence.
        value: The flagged value.
        score: Method-specific distance. Z-score, modified z-score, or the
            distance past the fence measured in IQR units.
        method: Method that flagged the value.
        explanation: Human-readable reason.
    """

    index: int
    value: float
    score: float
    method: str
    explanation: str


@dataclass(frozen=True)
class AnomalyReport:
    """Result of an outlier scan.

    Attributes:
        method: Method used.
        outliers: Flagged values in input order.
        used: Number of finite values that were analysed.
        skipped: Number of inputs that were None or not finite.
        note: Set when the scan could not run meaningfully, such as too few
            points or no variation. Empty otherwise.
    """

    method: str
    outliers: tuple[Outlier, ...]
    used: int
    skipped: int
    note: str = ""


def _clean(values: Iterable[Any]) -> tuple[list[tuple[int, float]], int]:
    """Return ``(index, float)`` pairs for usable inputs, and the number skipped."""
    usable: list[tuple[int, float]] = []
    skipped = 0
    for index, raw in enumerate(values):
        if raw is None or isinstance(raw, bool):
            skipped += 1
            continue
        if isinstance(raw, Decimal):
            if not raw.is_finite():
                skipped += 1
                continue
            number = float(raw)
        else:
            try:
                number = float(raw)
            except (TypeError, ValueError):
                skipped += 1
                continue
        if not math.isfinite(number):
            skipped += 1
            continue
        usable.append((index, number))
    return usable, skipped


def _quantile(sorted_values: Sequence[float], fraction: float) -> float:
    """Linear-interpolation quantile of a sorted, non-empty sequence (fraction in 0-1)."""
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = fraction * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    weight = position - lower
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * weight


def _insufficient(method: str, used: int, skipped: int, needed: int) -> AnomalyReport:
    return AnomalyReport(
        method=method,
        outliers=(),
        used=used,
        skipped=skipped,
        note=f"insufficient data: {method} needs at least {needed} finite values, got {used}",
    )


def zscore_outliers(values: Sequence[Any], *, threshold: float = 3.0) -> AnomalyReport:
    """Flag values whose sample z-score magnitude is at least ``threshold``.

    Raises:
        ValueError: If ``threshold`` is not positive.
    """
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    usable, skipped = _clean(values)
    if len(usable) < MIN_POINTS_ZSCORE:
        return _insufficient("zscore", len(usable), skipped, MIN_POINTS_ZSCORE)
    numbers = [number for _, number in usable]
    mean = statistics.fmean(numbers)
    spread = statistics.stdev(numbers)
    if spread == 0:
        return AnomalyReport("zscore", (), len(usable), skipped, note="no variation in the series")
    outliers: list[Outlier] = []
    for index, number in usable:
        score = (number - mean) / spread
        if abs(score) >= threshold:
            side = "above" if score > 0 else "below"
            outliers.append(
                Outlier(
                    index=index,
                    value=number,
                    score=round(score, 4),
                    method="zscore",
                    explanation=(
                        f"{number:g} is {abs(score):.2f} standard deviations {side} the mean ({mean:.4g})"
                    ),
                )
            )
    return AnomalyReport("zscore", tuple(outliers), len(usable), skipped)


def iqr_outliers(values: Sequence[Any], *, k: float = 1.5) -> AnomalyReport:
    """Flag values beyond the Tukey fences ``Q1 - k*IQR`` and ``Q3 + k*IQR``.

    When the interquartile range is zero, the series has no spread to measure
    against, so nothing is flagged and the report says so in ``note``.

    Raises:
        ValueError: If ``k`` is negative.
    """
    if k < 0:
        raise ValueError("k must be non-negative")
    usable, skipped = _clean(values)
    if len(usable) < MIN_POINTS_IQR:
        return _insufficient("iqr", len(usable), skipped, MIN_POINTS_IQR)
    ordered = sorted(number for _, number in usable)
    q1 = _quantile(ordered, 0.25)
    q3 = _quantile(ordered, 0.75)
    iqr = q3 - q1
    if iqr == 0:
        return AnomalyReport("iqr", (), len(usable), skipped, note="zero interquartile range")
    lower = q1 - k * iqr
    upper = q3 + k * iqr
    outliers: list[Outlier] = []
    for index, number in usable:
        if number > upper:
            score = (number - q3) / iqr
            text = f"{number:g} is above the upper fence {upper:.4g} (Q3 + {k:g} x IQR)"
        elif number < lower:
            score = (q1 - number) / iqr
            text = f"{number:g} is below the lower fence {lower:.4g} (Q1 - {k:g} x IQR)"
        else:
            continue
        outliers.append(
            Outlier(index=index, value=number, score=round(score, 4), method="iqr", explanation=text)
        )
    return AnomalyReport("iqr", tuple(outliers), len(usable), skipped)


def mad_outliers(values: Sequence[Any], *, threshold: float = 3.5) -> AnomalyReport:
    """Flag values whose modified z-score magnitude exceeds ``threshold``.

    The modified z-score is ``0.6745 * (x - median) / MAD``. When the MAD is
    zero, the mean absolute deviation scaled by 1.253314 is used instead. If
    that is also zero, the series has no variation and nothing is flagged.

    Raises:
        ValueError: If ``threshold`` is not positive.
    """
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    usable, skipped = _clean(values)
    if len(usable) < MIN_POINTS_MAD:
        return _insufficient("mad", len(usable), skipped, MIN_POINTS_MAD)
    numbers = [number for _, number in usable]
    center = statistics.median(numbers)
    deviations = [abs(number - center) for number in numbers]
    mad = statistics.median(deviations)
    if mad > 0:
        scale = MAD_CONSISTENCY / mad
        basis = f"median absolute deviation {mad:.4g}"
    else:
        mean_ad = statistics.fmean(deviations)
        if mean_ad == 0:
            return AnomalyReport("mad", (), len(usable), skipped, note="no variation in the series")
        scale = 1.0 / (MEAN_AD_CONSISTENCY * mean_ad)
        basis = f"mean absolute deviation {mean_ad:.4g} (MAD is zero)"
    outliers: list[Outlier] = []
    for index, number in usable:
        score = (number - center) * scale
        if abs(score) > threshold:
            side = "above" if score > 0 else "below"
            outliers.append(
                Outlier(
                    index=index,
                    value=number,
                    score=round(score, 4),
                    method="mad",
                    explanation=f"{number:g} is {side} the median {center:.4g} by a modified z-score of "
                    f"{abs(score):.2f} using the {basis}",
                )
            )
    return AnomalyReport("mad", tuple(outliers), len(usable), skipped)


def detect_outliers(values: Sequence[Any], *, method: str = "iqr", **options: float) -> AnomalyReport:
    """Dispatch to one of the outlier methods by name.

    Raises:
        ValueError: If the method is unknown.
    """
    runners = {"zscore": zscore_outliers, "iqr": iqr_outliers, "mad": mad_outliers}
    runner = runners.get(method)
    if runner is None:
        raise ValueError(f"method must be one of: {', '.join(METHODS)}")
    report = runner(values, **options)
    logger.debug("%s scan flagged %d of %d value(s)", method, len(report.outliers), report.used)
    return report
