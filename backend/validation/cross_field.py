"""Cross-field business rules for extracted documents.

Each rule takes the whole extracted document (a mapping) and returns a list of
:class:`~backend.validation.rules.ValidationIssue`. An empty list means the rule
passed or could not be evaluated because the inputs it needs are absent. A value
that is present but unreadable is reported as a warning, because it prevents the
check rather than proving the document wrong.

Expected document shape (all keys optional unless a rule says otherwise)::

    {
        "line_items": [{"amount": "1,500.00", "tax_rate": "18%", "currency": "INR"}],
        "subtotal": "1500.00",
        "tax_amount": "270.00",
        "total_amount": "1770.00",
        "issue_date": "2024-03-01",
        "due_date": "2024-03-31",
        "currency": "INR",
        "discount_percent": 5,
    }
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from decimal import Decimal, InvalidOperation
from typing import Any

from ..normalization.dates import AmbiguityPolicy, DateParseError, parse_date
from ..normalization.money import Money, MoneyParseError, parse_amount, resolve_currency_code
from .rules import Severity, ValidationIssue

logger = logging.getLogger(__name__)

DEFAULT_TOLERANCE = Decimal("0.01")
PERCENT_SUFFIXES = ("_percent", "_pct", "_percentage")
PERCENT_KEYS = frozenset({"percentage", "percent"})
LINE_PERCENT_KEYS = ("tax_rate", "discount_percent")

CrossRule = Callable[[Mapping[str, Any]], list[ValidationIssue]]


def _is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _read_amount(
    source: Mapping[str, Any],
    key: str,
    label: str,
) -> tuple[Decimal | None, ValidationIssue | None]:
    """Read a monetary value. Returns ``(amount, issue)``; both are None when missing."""
    value = source.get(key)
    if _is_missing(value):
        return None, None
    if isinstance(value, Money):
        return value.amount, None
    if isinstance(value, bool) or isinstance(value, float):
        return None, ValidationIssue(label, "unparseable_amount", f"{label} must be a text or decimal amount", Severity.WARNING)
    if isinstance(value, Decimal):
        return value, None
    if isinstance(value, int):
        return Decimal(value), None
    if isinstance(value, str):
        try:
            return parse_amount(value), None
        except MoneyParseError as exc:
            return None, ValidationIssue(label, "unparseable_amount", f"{label}: {exc}", Severity.WARNING)
    return None, ValidationIssue(label, "unparseable_amount", f"{label} has unsupported type {type(value).__name__}", Severity.WARNING)


def _line_items(document: Mapping[str, Any], issues: list[ValidationIssue]) -> list[Mapping[str, Any]]:
    """Return the line items as mappings, recording a warning for malformed entries."""
    raw = document.get("line_items")
    if _is_missing(raw) or raw == []:
        return []
    if not isinstance(raw, (list, tuple)):
        issues.append(ValidationIssue("line_items", "invalid_structure", "line_items must be a list", Severity.WARNING))
        return []
    items: list[Mapping[str, Any]] = []
    for index, entry in enumerate(raw):
        if isinstance(entry, Mapping):
            items.append(entry)
        else:
            issues.append(ValidationIssue(
                f"line_items[{index}]", "invalid_structure", "line item must be a mapping", Severity.WARNING,
            ))
    return items


def check_invoice_total(
    document: Mapping[str, Any],
    *,
    tolerance: Decimal = DEFAULT_TOLERANCE,
) -> list[ValidationIssue]:
    """Verify ``total_amount == (subtotal or sum of line amounts) + tax_amount``.

    The subtotal is taken from ``subtotal`` when present and otherwise from the sum
    of ``line_items[*].amount``. If ``subtotal`` and the line items are both present,
    they must agree as well. Missing tax counts as zero. If any line amount is missing
    the total cannot be verified, so only a warning is produced.

    Args:
        document: The extracted document.
        tolerance: Largest absolute difference that still counts as equal.

    Raises:
        ValueError: If ``tolerance`` is negative.
    """
    if tolerance < 0:
        raise ValueError("tolerance must not be negative")
    issues: list[ValidationIssue] = []
    total, problem = _read_amount(document, "total_amount", "total_amount")
    if problem is not None:
        return [problem]
    if total is None:
        return issues

    items = _line_items(document, issues)
    line_sum = Decimal("0")
    complete = True
    for index, item in enumerate(items):
        amount, problem = _read_amount(item, "amount", f"line_items[{index}].amount")
        if problem is not None:
            issues.append(problem)
            complete = False
        elif amount is None:
            complete = False
        else:
            line_sum += amount
    if items and not complete:
        issues.append(ValidationIssue(
            "total_amount", "incomplete_line_items",
            "some line amounts are missing, so the total could not be verified", Severity.WARNING,
        ))
        return issues

    subtotal, problem = _read_amount(document, "subtotal", "subtotal")
    if problem is not None:
        return issues + [problem]
    tax, problem = _read_amount(document, "tax_amount", "tax_amount")
    if problem is not None:
        return issues + [problem]

    if subtotal is not None and items and abs(line_sum - subtotal) > tolerance:
        issues.append(ValidationIssue(
            "subtotal", "subtotal_mismatch",
            f"subtotal {subtotal} differs from the sum of line items {line_sum}",
        ))
    base = subtotal if subtotal is not None else (line_sum if items else None)
    if base is None:
        return issues
    expected = base + (tax or Decimal("0"))
    if abs(expected - total) > tolerance:
        issues.append(ValidationIssue(
            "total_amount", "total_mismatch",
            f"total {total} differs from expected {expected} (base {base} plus tax {tax or 0})",
        ))
    return issues


def check_due_date(
    document: Mapping[str, Any],
    *,
    issue_key: str = "issue_date",
    due_key: str = "due_date",
    ambiguous: AmbiguityPolicy | str = AmbiguityPolicy.RAISE,
) -> list[ValidationIssue]:
    """Ensure the due date is not before the issue date.

    A due date equal to the issue date is allowed. Dates that cannot be read
    produce a warning and not an error, since the check simply cannot run.
    """
    issue_raw = document.get(issue_key)
    due_raw = document.get(due_key)
    if _is_missing(issue_raw) or _is_missing(due_raw):
        return []
    parsed: dict[str, Any] = {}
    for key, raw in ((issue_key, issue_raw), (due_key, due_raw)):
        try:
            parsed[key] = parse_date(raw, ambiguous=ambiguous)
        except (DateParseError, TypeError) as exc:
            return [ValidationIssue(key, "unreadable_date", f"{key}: {exc}", Severity.WARNING)]
    if parsed[due_key] < parsed[issue_key]:
        return [ValidationIssue(
            due_key, "due_before_issue",
            f"due date {parsed[due_key].isoformat()} is before issue date {parsed[issue_key].isoformat()}",
        )]
    return []


def check_currency_consistency(document: Mapping[str, Any]) -> list[ValidationIssue]:
    """Require every currency mentioned in the document to be the same.

    The top-level ``currency`` and each ``line_items[*].currency`` are compared after
    resolving symbols and words to ISO codes (for example ``Rs.`` becomes ``INR``).
    Values that cannot be resolved give a warning.
    """
    issues: list[ValidationIssue] = []
    found: dict[str, str] = {}

    def _record(label: str, raw: Any) -> None:
        if _is_missing(raw):
            return
        code = resolve_currency_code(str(raw))
        if code is None:
            issues.append(ValidationIssue(label, "unknown_currency", f"unknown currency {raw!r}", Severity.WARNING))
        else:
            found[label] = code

    _record("currency", document.get("currency"))
    for index, item in enumerate(_line_items(document, issues)):
        _record(f"line_items[{index}].currency", item.get("currency"))

    distinct = sorted(set(found.values()))
    if len(distinct) > 1:
        sources = ", ".join(f"{label}={code}" for label, code in sorted(found.items()))
        issues.append(ValidationIssue(
            "currency", "mixed_currency", f"document mixes currencies: {sources}",
        ))
    return issues


def _parse_percent(value: Any) -> Decimal:
    """Parse ``18``, ``18.5``, ``"18%"`` or ``"18.5 %"`` into a Decimal percentage."""
    if isinstance(value, bool):
        raise ValueError("booleans are not percentages")
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, int):
        result = Decimal(value)
    elif isinstance(value, float):
        result = Decimal(str(value))
    elif isinstance(value, str):
        text = value.strip().rstrip("%").strip().replace(",", "")
        try:
            result = Decimal(text)
        except InvalidOperation as exc:
            raise ValueError(f"not a percentage: {value!r}") from exc
    else:
        raise ValueError(f"unsupported percentage type: {type(value).__name__}")
    if not result.is_finite():
        raise ValueError("percentage must be finite")
    return result


def _percent_issue(label: str, raw: Any) -> ValidationIssue | None:
    """Return an issue when ``raw`` is not a percentage between 0 and 100."""
    try:
        percent = _parse_percent(raw)
    except ValueError as exc:
        return ValidationIssue(label, "invalid_percent", str(exc))
    if not Decimal("0") <= percent <= Decimal("100"):
        return ValidationIssue(label, "percent_out_of_range", f"{label} {percent} is outside 0..100")
    return None


def check_percentages(document: Mapping[str, Any]) -> list[ValidationIssue]:
    """Ensure every percentage in the document lies between 0 and 100 inclusive.

    Checked fields are top-level keys named ``percent``, ``percentage`` or ending in
    ``_percent``, ``_pct`` or ``_percentage``, and per line item ``tax_rate`` and
    ``discount_percent``. Empty values are skipped.
    """
    issues: list[ValidationIssue] = []
    for key, value in document.items():
        if not isinstance(key, str):
            continue
        if key in PERCENT_KEYS or key.endswith(PERCENT_SUFFIXES):
            if _is_missing(value):
                continue
            issue = _percent_issue(key, value)
            if issue is not None:
                issues.append(issue)
    for index, item in enumerate(_line_items(document, issues)):
        for key in LINE_PERCENT_KEYS:
            value = item.get(key)
            if _is_missing(value):
                continue
            issue = _percent_issue(f"line_items[{index}].{key}", value)
            if issue is not None:
                issues.append(issue)
    return issues


CROSS_FIELD_RULES: tuple[tuple[str, CrossRule], ...] = (
    ("invoice_total", check_invoice_total),
    ("due_date_order", check_due_date),
    ("currency_consistency", check_currency_consistency),
    ("percentage_range", check_percentages),
)


__all__ = [
    "CROSS_FIELD_RULES",
    "CrossRule",
    "DEFAULT_TOLERANCE",
    "check_currency_consistency",
    "check_due_date",
    "check_invoice_total",
    "check_percentages",
]
