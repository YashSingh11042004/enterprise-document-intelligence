"""Build one JSON-serialisable summary payload for dashboard charts.

:func:`build_dashboard` runs the aggregation, trend and anomaly modules over a
set of extraction records and returns a plain ``dict``. Monetary amounts are
exact strings, and chart series are floats, so the payload can go straight to
``json.dumps`` and then to a charting library.

Payload layout::

    {
      "generated_at": "...",
      "summary": {...},                # counts and totals
      "by_document_type": [...],       # aggregation per type
      "by_month": [...],               # aggregation per month
      "month_over_month": [...],       # change per month
      "moving_average": {...},         # trailing average series
      "trend": {...},                  # up / down / flat label
      "anomalies": {...},              # outliers with explanations
      "charts": {...},                 # label/value arrays ready for plotting
      "warnings": [...]                # plain-language data-quality notes
    }
"""
from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Final

from .aggregate import (
    DEFAULT_PERCENTILES,
    AggregationReport,
    aggregate,
    extract_values,
    format_money,
    get_path,
)
from .anomaly import METHODS, AnomalyReport, detect_outliers
from .trends import classify_trend, fill_missing_months, month_over_month, simple_moving_average

logger = logging.getLogger(__name__)

DEFAULT_VALUE_PATH: Final[str] = "fields.total_amount"
DEFAULT_DATE_PATH: Final[str] = "created_at"
DEFAULT_TYPE_PATH: Final[str] = "document_type"
DEFAULT_MOVING_WINDOW: Final[int] = 3
MAX_ANOMALY_ITEMS: Final[int] = 25


def _record_label(record: Mapping[str, Any], position: int) -> str:
    for key in ("filename", "document_id", "id"):
        value = get_path(record, key)
        if value not in (None, ""):
            return str(value)
    return f"record {position}"


def _money(value: Decimal | None) -> str | None:
    return format_money(value)


def _summary(
    records: Sequence[Mapping[str, Any]],
    by_type: AggregationReport,
    value_pairs: list[tuple[int, Decimal]],
    value_skipped: int,
    value_path: str | None,
) -> dict[str, Any]:
    grand_total = sum((value for _, value in value_pairs), Decimal(0))
    return {
        "records": len(records),
        "document_types": len(by_type.groups),
        "records_with_value": len(value_pairs) if value_path else None,
        "records_without_value": value_skipped if value_path else None,
        "total_value": _money(grand_total) if value_path else None,
        "value_path": value_path,
    }


def _monthly_series(by_month: AggregationReport, value_path: str | None) -> list[tuple[str, Decimal]]:
    if value_path is None:
        return [(group.key, Decimal(group.count)) for group in by_month.groups]
    return [(group.key, group.total) for group in by_month.groups]


def _anomaly_payload(
    report: AnomalyReport,
    value_pairs: list[tuple[int, Decimal]],
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    for outlier in report.outliers[:MAX_ANOMALY_ITEMS]:
        record_index, amount = value_pairs[outlier.index]
        items.append(
            {
                "document": _record_label(records[record_index], record_index + 1),
                "value": _money(amount),
                "score": outlier.score,
                "explanation": outlier.explanation,
            }
        )
    return {
        "method": report.method,
        "used": report.used,
        "skipped": report.skipped,
        "note": report.note,
        "total_outliers": len(report.outliers),
        "items": items,
    }


def build_dashboard(
    records: Sequence[Mapping[str, Any]],
    *,
    value_path: str | None = DEFAULT_VALUE_PATH,
    date_path: str = DEFAULT_DATE_PATH,
    type_path: str = DEFAULT_TYPE_PATH,
    now: datetime | None = None,
    percentiles: Sequence[float] = DEFAULT_PERCENTILES,
    moving_window: int = DEFAULT_MOVING_WINDOW,
    anomaly_method: str = "iqr",
) -> dict[str, Any]:
    """Assemble the dashboard payload.

    Args:
        records: Extraction records, each optionally carrying a date and a numeric field.
        value_path: Dotted path to the amount to total. None gives counts only.
        date_path: Dotted path to the document date used for monthly grouping.
        type_path: Dotted path to the document type.
        now: Timestamp for ``generated_at``. Defaults to the current UTC time.
            Pass a fixed value for reproducible output.
        percentiles: Percentiles included in each group.
        moving_window: Window length for the trailing average.
        anomaly_method: ``zscore``, ``iqr`` or ``mad``.

    Raises:
        ValueError: For an invalid window, method or percentile.
    """
    if moving_window < 1:
        raise ValueError("moving_window must be at least 1")
    if anomaly_method not in METHODS:
        raise ValueError(f"anomaly_method must be one of: {', '.join(METHODS)}")
    materialised = list(records)
    timestamp = now if now is not None else datetime.now(UTC)
    by_type = aggregate(materialised, group_by="document_type", value_path=value_path, type_path=type_path, percentiles=percentiles)
    by_month = aggregate(materialised, group_by="month", value_path=value_path, date_path=date_path, percentiles=percentiles)
    value_pairs, value_skipped = extract_values(materialised, value_path) if value_path else ([], 0)

    warnings: list[str] = []
    if by_month.skipped_missing:
        warnings.append(f"{by_month.skipped_missing} record(s) have no date and are left out of monthly charts")
    if by_month.skipped_invalid:
        warnings.append(f"{by_month.skipped_invalid} record(s) have an unreadable date")
    if value_path and value_skipped:
        warnings.append(f"{value_skipped} record(s) have no numeric {value_path} value")

    series = fill_missing_months(_monthly_series(by_month, value_path)) if by_month.groups else []
    changes = month_over_month(series)
    values_only = [value for _, value in series]
    averages = simple_moving_average(values_only, moving_window) if values_only else []
    direction = classify_trend([float(v) for v in values_only]) if values_only else "insufficient"

    anomaly_report = detect_outliers([float(v) for _, v in value_pairs], method=anomaly_method) if value_pairs else None
    anomalies = (
        _anomaly_payload(anomaly_report, value_pairs, materialised)
        if anomaly_report is not None
        else {"method": anomaly_method, "used": 0, "skipped": 0, "note": "no values to analyse", "total_outliers": 0, "items": []}
    )

    payload: dict[str, Any] = {
        "generated_at": timestamp.isoformat(),
        "summary": _summary(materialised, by_type, value_pairs, value_skipped, value_path),
        "by_document_type": [group.to_dict() for group in by_type.groups],
        "by_month": [group.to_dict() for group in by_month.groups],
        "month_over_month": [
            {
                "month": change.month,
                "value": _money(change.value),
                "previous": _money(change.previous),
                "change": _money(change.change),
                "pct_change": None if change.pct_change is None else str(change.pct_change),
            }
            for change in changes
        ],
        "moving_average": {
            "window": moving_window,
            "points": [
                {"month": month, "value": None if avg is None else float(round(avg, 2))}
                for (month, _), avg in zip(series, averages, strict=True)
            ],
        },
        "trend": {"direction": direction, "months": len(series)},
        "anomalies": anomalies,
        "charts": {
            "document_type_counts": {
                "labels": [group.key for group in by_type.groups],
                "values": [group.count for group in by_type.groups],
            },
            "monthly_totals": {
                "labels": [month for month, _ in series],
                "values": [float(value) for value in values_only],
            },
            "moving_average": {
                "labels": [month for month, _ in series],
                "values": [None if avg is None else float(round(avg, 2)) for avg in averages],
            },
        },
        "warnings": warnings,
    }
    logger.info("built dashboard for %d record(s)", len(materialised))
    return payload
