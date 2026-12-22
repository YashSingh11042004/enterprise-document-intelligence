"""Tests for backend.analytics: aggregation, outliers, trends and the dashboard payload."""
from __future__ import annotations

import json
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any

import pytest

from backend.analytics import (
    aggregate,
    build_dashboard,
    classify_trend,
    detect_outliers,
    fill_missing_months,
    format_money,
    get_path,
    iqr_outliers,
    least_squares_slope,
    mad_outliers,
    month_from_ordinal,
    month_ordinal,
    month_over_month,
    parse_month,
    percentile,
    simple_moving_average,
    to_decimal,
    zscore_outliers,
)


def dec(text: str) -> Decimal:
    return Decimal(text)


def invoice(day: str, amount: Any, doc_type: str = "invoice", **extra: Any) -> dict[str, Any]:
    record: dict[str, Any] = {"document_type": doc_type, "created_at": day, "fields": {"total_amount": amount}}
    record.update(extra)
    return record


# ---------------------------------------------------------------------------
# Value parsing and paths
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("₹1,25,000.50", dec("125000.50")),
        ("$1,200", dec("1200")),
        (" 450.00 ", dec("450.00")),
        ("(450.00)", dec("-450.00")),
        ("-12", dec("-12")),
        ("+7", dec("7")),
        (42, dec("42")),
        (dec("3.10"), dec("3.10")),
        (0.1, dec("0.1")),
        ("1e3", None),
        ("abc", None),
        ("", None),
        ("   ", None),
        (True, None),
        (None, None),
        (float("nan"), None),
        (float("inf"), None),
        (dec("NaN"), None),
        (["12"], None),
    ],
)
def test_to_decimal_parses_money_or_refuses(raw: Any, expected: Decimal | None):
    assert to_decimal(raw) == expected


def test_parse_month_accepts_common_date_shapes():
    assert parse_month("2025-03") == "2025-03"
    assert parse_month("2025-03-14") == "2025-03"
    assert parse_month("2025-03-14T10:22:00+05:30") == "2025-03"
    assert parse_month("2025-03-14 10:22") == "2025-03"
    assert parse_month(date(2024, 12, 31)) == "2024-12"
    assert parse_month(datetime(2024, 1, 2, tzinfo=UTC)) == "2024-01"


@pytest.mark.parametrize("bad", ["2025-13", "2025-02-30", "March 2025", "25-03", None, 20250314])
def test_parse_month_rejects_unreadable_values(bad: Any):
    with pytest.raises(ValueError):
        parse_month(bad)


def test_get_path_walks_mappings_and_lists():
    record = {"items": [{"sku": "A"}, {"sku": "B"}], "meta": {"ok": False}}
    assert get_path(record, "items.1.sku") == "B"
    assert get_path(record, "meta.ok") is False
    assert get_path(record, "items.5.sku") is None
    assert get_path(record, "items.-1.sku") is None
    assert get_path(record, "missing.deep") is None
    assert get_path(record, "meta.ok.deeper") is None


def test_percentile_interpolates_between_ranks():
    values = [dec("1"), dec("2"), dec("3"), dec("4")]
    assert percentile(values, 0) == dec("1")
    assert percentile(values, 100) == dec("4")
    assert percentile(values, 50) == dec("2.5")
    assert percentile(values, 25) == dec("1.75")
    assert percentile([dec("7")], 90) == dec("7")
    with pytest.raises(ValueError):
        percentile([], 50)
    with pytest.raises(ValueError):
        percentile(values, 101)


def test_format_money_rounds_half_up_to_two_places():
    assert format_money(dec("2.345")) == "2.35"
    assert format_money(dec("2.344")) == "2.34"
    assert format_money(dec("-1.005")) == "-1.01"
    assert format_money(None) is None


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------


def test_group_by_document_type_computes_full_statistics():
    records = [
        invoice("2025-01-01", "100"),
        invoice("2025-01-02", "200"),
        invoice("2025-01-03", "300"),
        invoice("2025-01-04", "400"),
        invoice("2025-01-05", "not a number"),
        invoice("2025-01-06", "50", doc_type="receipt"),
    ]
    report = aggregate(records, group_by="document_type", value_path="fields.total_amount")
    by_key = {group.key: group for group in report.groups}
    inv = by_key["invoice"]
    assert inv.count == 5
    assert inv.values == 4
    assert inv.total == dec("1000")
    assert inv.mean == dec("250")
    assert inv.minimum == dec("100")
    assert inv.maximum == dec("400")
    assert inv.median == dec("250")
    assert set(inv.percentiles) == {"p25", "p50", "p75", "p90"}
    assert inv.percentiles["p25"] == dec("175")
    assert by_key["receipt"].total == dec("50")
    assert report.records_with_value == 5
    assert report.records_grouped == 6


def test_decimal_sums_are_exact_where_floats_drift():
    records = [{"document_type": "x", "fields": {"total_amount": "0.1"}} for _ in range(10)]
    report = aggregate(records, value_path="fields.total_amount")
    assert report.groups[0].total == dec("1.0")
    naive = 0.0
    for _ in range(10):
        naive += 0.1
    assert naive != 1.0  # plain float accumulation drifts; the Decimal path does not


def test_group_by_month_is_chronological_and_reports_skips():
    records = [
        invoice("2025-02-14", "10"),
        invoice("2025-01-03T09:00:00Z", "20"),
        invoice("2025-02-01", "30"),
        {"document_type": "invoice", "fields": {"total_amount": "5"}},
        {"document_type": "invoice", "created_at": "sometime", "fields": {"total_amount": "5"}},
    ]
    report = aggregate(records, group_by="month", value_path="fields.total_amount")
    assert [group.key for group in report.groups] == ["2025-01", "2025-02"]
    assert report.groups[1].total == dec("40")
    assert report.skipped_missing == 1
    assert report.skipped_invalid == 1


def test_group_by_field_uses_missing_bucket():
    records = [
        {"vendor": {"name": "Acme"}, "fields": {"total_amount": "10"}},
        {"vendor": {"name": "Acme"}, "fields": {"total_amount": "15"}},
        {"fields": {"total_amount": "7"}},
    ]
    report = aggregate(records, group_by="field", group_path="vendor.name", value_path="fields.total_amount")
    keys = {group.key: group for group in report.groups}
    assert keys["Acme"].total == dec("25")
    assert keys["(missing)"].count == 1


def test_count_only_aggregation_and_empty_input():
    records = [invoice("2025-01-01", "1"), invoice("2025-01-02", "2", doc_type="receipt")]
    report = aggregate(records)
    assert [(g.key, g.count, g.values, g.total, g.mean) for g in report.groups] == [
        ("invoice", 1, 0, dec("0"), None),
        ("receipt", 1, 0, dec("0"), None),
    ]
    empty = aggregate([])
    assert empty.groups == () and empty.records_total == 0


def test_aggregation_rejects_bad_options():
    with pytest.raises(ValueError):
        aggregate([], group_by="colour")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        aggregate([], group_by="field")
    with pytest.raises(ValueError):
        aggregate([], percentiles=[150])


def test_report_and_group_serialise_to_json():
    report = aggregate([invoice("2025-01-01", "12.50")], group_by="month", value_path="fields.total_amount")
    payload = json.loads(json.dumps(report.to_dict()))
    assert payload["groups"][0]["key"] == "2025-01"
    assert payload["groups"][0]["total"] == "12.50"
    assert payload["groups"][0]["percentiles"]["p50"] == "12.50"


# ---------------------------------------------------------------------------
# Anomaly detection
# ---------------------------------------------------------------------------


def test_iqr_flags_extreme_value_with_explanation():
    series = [10, 11, 12, 10, 11, 12, 10, 11, 500]
    report = iqr_outliers(series)
    assert [outlier.index for outlier in report.outliers] == [8]
    outlier = report.outliers[0]
    assert outlier.value == 500
    assert "above the upper fence" in outlier.explanation
    assert report.used == 9 and report.skipped == 0


def test_iqr_flags_low_values_and_respects_k():
    series = [100, 102, 101, 99, 100, 103, 98, 40]
    assert [o.index for o in iqr_outliers(series).outliers] == [7]
    assert iqr_outliers(series, k=30).outliers == ()
    assert "below the lower fence" in iqr_outliers(series).outliers[0].explanation
    with pytest.raises(ValueError):
        iqr_outliers(series, k=-1)


def test_iqr_zero_spread_flags_nothing_and_says_why():
    report = iqr_outliers([5, 5, 5, 5, 5, 9])
    assert report.outliers == ()
    assert report.note == "zero interquartile range"


def test_outlier_methods_skip_missing_and_non_finite_inputs():
    series = [10, None, float("nan"), 11, 12, 10, 11, 12, 300, "13", True]
    report = iqr_outliers(series)
    assert report.skipped == 3
    assert report.used == 8
    assert [o.index for o in report.outliers] == [8]


def test_small_series_return_an_insufficient_data_note():
    for method in ("zscore", "iqr", "mad"):
        report = detect_outliers([1, 2, 3], method=method)
        assert report.outliers == ()
        assert "insufficient data" in report.note


def test_zscore_detects_outlier_in_a_twenty_point_series():
    series = [100 + (i % 3) for i in range(20)] + [1000]
    report = zscore_outliers(series, threshold=3.0)
    assert [o.index for o in report.outliers] == [20]
    assert report.outliers[0].score > 3
    assert "standard deviations above the mean" in report.outliers[0].explanation
    with pytest.raises(ValueError):
        zscore_outliers(series, threshold=0)


def test_zscore_on_constant_series_reports_no_variation():
    report = zscore_outliers([7] * 10)
    assert report.outliers == ()
    assert report.note == "no variation in the series"


def test_mad_is_robust_and_falls_back_when_mad_is_zero():
    robust = mad_outliers([5, 5, 5, 5, 5, 5, 5, 50])
    assert [o.index for o in robust.outliers] == [7]
    assert "median" in robust.outliers[0].explanation
    assert "MAD is zero" in robust.outliers[0].explanation
    varied = mad_outliers([10, 11, 12, 11, 10, 12, 11, 80])
    assert [o.index for o in varied.outliers] == [7]
    flat = mad_outliers([3] * 8)
    assert flat.note == "no variation in the series"


def test_detect_outliers_dispatches_and_rejects_unknown_methods():
    assert detect_outliers([1, 1, 1, 1, 1, 50], method="mad").method == "mad"
    with pytest.raises(ValueError):
        detect_outliers([1, 2, 3, 4, 5], method="magic")


def test_decimal_inputs_are_accepted_by_outlier_methods():
    series = [dec("10"), dec("11"), dec("12"), dec("10"), dec("1000")]
    assert [o.index for o in iqr_outliers(series).outliers] == [4]


# ---------------------------------------------------------------------------
# Trends
# ---------------------------------------------------------------------------


def test_month_ordinals_round_trip_and_validate():
    assert month_ordinal("2025-01") + 1 == month_ordinal("2025-02")
    assert month_ordinal("2024-12") + 1 == month_ordinal("2025-01")
    assert month_from_ordinal(month_ordinal("2031-07")) == "2031-07"
    with pytest.raises(ValueError):
        month_ordinal("2025-00")
    with pytest.raises(ValueError):
        month_ordinal("Jan 2025")


def test_fill_missing_months_inserts_gaps_with_fill_value():
    series = [("2025-03", dec("30")), ("2025-01", dec("10"))]
    filled = fill_missing_months(series)
    assert filled == [("2025-01", dec("10")), ("2025-02", dec("0")), ("2025-03", dec("30"))]
    assert fill_missing_months([]) == []
    with pytest.raises(ValueError):
        fill_missing_months([("2025-01", dec("1")), ("2025-01", dec("2"))])


def test_month_over_month_changes_and_percentages():
    series = [("2025-01", dec("100")), ("2025-02", dec("150")), ("2025-03", dec("0")), ("2025-04", dec("20"))]
    changes = month_over_month(series)
    assert changes[0].previous is None and changes[0].pct_change is None
    assert changes[1].change == dec("50")
    assert changes[1].pct_change == dec("50.00")
    assert changes[2].change == dec("-150")
    assert changes[2].pct_change == dec("-100.00")
    assert changes[3].previous == dec("0") and changes[3].pct_change is None


def test_month_over_month_does_not_compare_across_gaps():
    series = [("2025-01", dec("100")), ("2025-03", dec("300"))]
    changes = month_over_month(series)
    assert changes[1].previous is None
    assert changes[1].change is None


def test_simple_moving_average_windows():
    values = [dec("1"), dec("2"), dec("3"), dec("4"), dec("5")]
    averages = simple_moving_average(values, 3)
    assert averages[:2] == [None, None]
    assert averages[2:] == [dec("2"), dec("3"), dec("4")]
    assert simple_moving_average(values, 1) == values
    assert simple_moving_average([], 2) == []
    with pytest.raises(ValueError):
        simple_moving_average(values, 0)


def test_least_squares_slope_and_trend_labels():
    assert least_squares_slope([1, 2, 3]) == pytest.approx(1.0)
    assert least_squares_slope([5, 5, 5]) == pytest.approx(0.0)
    with pytest.raises(ValueError):
        least_squares_slope([1])
    assert classify_trend([1, 2, 3, 4]) == "up"
    assert classify_trend([4, 3, 2, 1]) == "down"
    assert classify_trend([100, 100.5, 100, 100.2]) == "flat"
    assert classify_trend([7]) == "insufficient"


def test_trend_labels_for_zero_mean_series_use_absolute_slope():
    assert classify_trend([-3, -1, 1, 3]) == "up"
    assert classify_trend([0, 0, 0, 0]) == "flat"


# ---------------------------------------------------------------------------
# Dashboard payload
# ---------------------------------------------------------------------------


def dashboard_records() -> list[dict[str, Any]]:
    rows = [
        ("2025-01-10", "1000", "invoice"),
        ("2025-02-10", "1100", "invoice"),
        ("2025-03-10", "1200", "receipt"),
        ("2025-05-10", "1300", "invoice"),
        ("2025-06-10", "1400", "invoice"),
        ("2025-07-10", "1500", "invoice"),
        ("2025-08-10", "1600", "invoice"),
        ("2025-09-10", "1700", "invoice"),
    ]
    records: list[dict[str, Any]] = [invoice(day, amount, doc_type=kind) for day, amount, kind in rows]
    records.append(invoice("2025-10-10", "90000", filename="big.pdf"))
    records.append({"document_type": "invoice", "fields": {"total_amount": "50"}})
    records.append({"document_type": "invoice", "created_at": "2025-10-11", "fields": {}})
    return records


def test_dashboard_payload_is_json_serialisable_and_complete():
    now = datetime(2025, 12, 1, 8, 30, tzinfo=UTC)
    payload = build_dashboard(dashboard_records(), now=now)
    encoded = json.dumps(payload)
    assert json.loads(encoded)["generated_at"] == "2025-12-01T08:30:00+00:00"
    assert set(payload) == {
        "generated_at",
        "summary",
        "by_document_type",
        "by_month",
        "month_over_month",
        "moving_average",
        "trend",
        "anomalies",
        "charts",
        "warnings",
    }


def test_dashboard_summary_and_warnings():
    payload = build_dashboard(dashboard_records(), now=datetime(2025, 12, 1, tzinfo=UTC))
    summary = payload["summary"]
    assert summary["records"] == 11
    assert summary["records_with_value"] == 10
    assert summary["records_without_value"] == 1
    assert summary["total_value"] == "100850.00"
    assert summary["document_types"] == 2
    assert any("no date" in message for message in payload["warnings"])
    assert any("no numeric" in message for message in payload["warnings"])


def test_dashboard_monthly_series_fills_gaps_and_tracks_changes():
    payload = build_dashboard(dashboard_records(), now=datetime(2025, 12, 1, tzinfo=UTC))
    charts = payload["charts"]
    labels = charts["monthly_totals"]["labels"]
    assert labels[0] == "2025-01" and labels[-1] == "2025-10"
    assert len(labels) == 10
    assert len(charts["moving_average"]["values"]) == len(labels)
    april = next(row for row in payload["month_over_month"] if row["month"] == "2025-04")
    assert april["value"] == "0.00"
    assert april["pct_change"] == "-100.00"
    may = next(row for row in payload["month_over_month"] if row["month"] == "2025-05")
    assert may["pct_change"] is None
    assert payload["moving_average"]["window"] == 3
    assert payload["trend"]["direction"] == "up"


def test_dashboard_anomalies_name_the_offending_document():
    payload = build_dashboard(dashboard_records(), now=datetime(2025, 12, 1, tzinfo=UTC))
    anomalies = payload["anomalies"]
    assert anomalies["method"] == "iqr"
    assert anomalies["total_outliers"] == 2
    documents = {item["document"]: item for item in anomalies["items"]}
    assert "big.pdf" in documents
    assert documents["big.pdf"]["value"] == "90000.00"
    assert "upper fence" in documents["big.pdf"]["explanation"]
    assert any(name.startswith("record ") for name in documents)


def test_dashboard_counts_only_mode_and_bad_options():
    records = [{"document_type": "invoice", "created_at": "2025-01-01"}, {"document_type": "receipt"}]
    payload = build_dashboard(records, value_path=None, now=datetime(2025, 1, 2, tzinfo=UTC))
    assert payload["summary"]["total_value"] is None
    assert payload["charts"]["document_type_counts"] == {"labels": ["invoice", "receipt"], "values": [1, 1]}
    assert payload["anomalies"]["note"] == "no values to analyse"
    with pytest.raises(ValueError):
        build_dashboard(records, moving_window=0)
    with pytest.raises(ValueError):
        build_dashboard(records, anomaly_method="nope")


def test_dashboard_handles_empty_input_without_errors():
    payload = build_dashboard([], now=datetime(2025, 1, 1, tzinfo=UTC))
    assert payload["summary"]["records"] == 0
    assert payload["trend"] == {"direction": "insufficient", "months": 0}
    assert payload["charts"]["monthly_totals"] == {"labels": [], "values": []}
    json.dumps(payload)


def test_dashboard_default_timestamp_is_timezone_aware():
    payload = build_dashboard([])
    stamp = datetime.fromisoformat(payload["generated_at"])
    assert stamp.tzinfo is not None
