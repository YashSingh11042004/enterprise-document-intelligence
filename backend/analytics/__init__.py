"""Analytics over extraction records: aggregation, outliers, trends and dashboard payloads.

* :func:`aggregate` groups records by document type, month or any field and
  computes Decimal-exact sums, means, medians and percentiles.
* :func:`detect_outliers` flags unusual values with z-score, IQR or MAD methods.
* :func:`month_over_month`, :func:`simple_moving_average` and :func:`classify_trend`
  describe how a monthly series moves.
* :func:`build_dashboard` combines all of the above into one JSON-ready dict.
"""
from .aggregate import (
    DEFAULT_PERCENTILES,
    GROUP_BY_OPTIONS,
    AggregationReport,
    GroupStats,
    aggregate,
    extract_values,
    format_money,
    get_path,
    parse_month,
    percentile,
    summarize_values,
    to_decimal,
)
from .anomaly import (
    AnomalyReport,
    Outlier,
    detect_outliers,
    iqr_outliers,
    mad_outliers,
    zscore_outliers,
)
from .dashboard_data import build_dashboard
from .trends import (
    MonthChange,
    classify_trend,
    fill_missing_months,
    least_squares_slope,
    month_from_ordinal,
    month_ordinal,
    month_over_month,
    simple_moving_average,
)

__all__ = [
    "DEFAULT_PERCENTILES",
    "GROUP_BY_OPTIONS",
    "AggregationReport",
    "AnomalyReport",
    "GroupStats",
    "MonthChange",
    "Outlier",
    "aggregate",
    "build_dashboard",
    "classify_trend",
    "detect_outliers",
    "extract_values",
    "fill_missing_months",
    "format_money",
    "get_path",
    "iqr_outliers",
    "least_squares_slope",
    "mad_outliers",
    "month_from_ordinal",
    "month_ordinal",
    "month_over_month",
    "parse_month",
    "percentile",
    "simple_moving_average",
    "summarize_values",
    "to_decimal",
    "zscore_outliers",
]
