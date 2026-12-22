"""Render extraction records as a Markdown report.

The report has three parts:

1. A title and an optional generation timestamp.
2. A summary table with one row per document, followed by counts per document type.
3. One section per document with a two-column table of every flattened field.

Every value that reaches the output is escaped. Pipes and backticks cannot
break table layout, and line breaks inside values become ``<br>`` so each field
stays on one row. Long values are truncated with an ellipsis.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from typing import Any, Final

from .csv_export import collect_columns, flatten_record

ID_KEYS: Final[tuple[str, ...]] = ("document_id", "id")
NAME_KEYS: Final[tuple[str, ...]] = ("filename", "name")
TYPE_KEYS: Final[tuple[str, ...]] = ("document_type", "type")
MAX_CELL_CHARS: Final[int] = 300
ELLIPSIS: Final[str] = "..."
_MARKDOWN_SPECIAL: Final[frozenset[str]] = frozenset("\\`*_[]<>|~")
_LINE_BREAKS: Final[tuple[str, ...]] = ("\r\n", "\n", "\r")


def escape_markdown(text: str) -> str:
    """Backslash-escape Markdown metacharacters and flatten line breaks.

    Line breaks become ``<br>`` so the result can sit inside a table cell.
    The output is safe to use anywhere in a Markdown document.
    """
    escaped = "".join(f"\\{ch}" if ch in _MARKDOWN_SPECIAL else ch for ch in text)
    for line_break in _LINE_BREAKS:
        escaped = escaped.replace(line_break, "<br>")
    return escaped


def format_value(value: Any) -> str:
    """Render a field value as plain display text, truncated to :data:`MAX_CELL_CHARS`."""
    if value is None:
        text = ""
    elif isinstance(value, bool):
        text = "true" if value else "false"
    elif isinstance(value, datetime):
        text = value.isoformat()
    else:
        text = str(value)
    if len(text) > MAX_CELL_CHARS:
        text = text[: MAX_CELL_CHARS - len(ELLIPSIS)] + ELLIPSIS
    return text


def pick(record: Mapping[str, Any], keys: Sequence[str], default: str) -> str:
    """Return the first non-empty value among ``keys``, or ``default``."""
    for key in keys:
        value = record.get(key)
        if value not in (None, ""):
            return str(value)
    return default


def document_label(record: Mapping[str, Any], index: int) -> str:
    """Human-readable label for a document: file name, then id, then position."""
    return pick(record, NAME_KEYS, pick(record, ID_KEYS, f"Document {index}"))


def document_type(record: Mapping[str, Any]) -> str:
    """Document type for grouping, or ``unclassified``."""
    return pick(record, TYPE_KEYS, "unclassified")


def render_markdown_report(
    records: Iterable[Mapping[str, Any]],
    *,
    title: str = "Extraction report",
    generated_at: datetime | None = None,
) -> str:
    """Build the Markdown report text.

    Args:
        records: Nested extraction records. Each record is flattened for display.
        title: Report heading.
        generated_at: Optional timestamp printed under the title. Pass a fixed
            value to make output reproducible.
    """
    flat_records = [flatten_record(record) for record in records]
    lines: list[str] = [f"# {escape_markdown(title)}", ""]
    if generated_at is not None:
        lines.extend([f"Generated: {generated_at.isoformat()}", ""])
    if not flat_records:
        lines.extend(["_No documents._", ""])
        return "\n".join(lines)

    lines.extend(_summary_section(flat_records))
    for index, record in enumerate(flat_records, start=1):
        lines.extend(_document_section(index, record))
    return "\n".join(lines).rstrip() + "\n"


def _summary_section(flat_records: list[dict[str, Any]]) -> list[str]:
    lines = ["## Summary", "", "| # | Document | Type | Fields |", "| --- | --- | --- | --- |"]
    for index, record in enumerate(flat_records, start=1):
        label = escape_markdown(format_value(document_label(record, index)))
        doc_type = escape_markdown(format_value(document_type(record)))
        lines.append(f"| {index} | {label} | {doc_type} | {len(record)} |")
    counts = Counter(document_type(record) for record in flat_records)
    lines.extend(["", "### Documents by type", "", "| Type | Documents |", "| --- | --- |"])
    for doc_type, total in sorted(counts.items()):
        lines.append(f"| {escape_markdown(format_value(doc_type))} | {total} |")
    lines.append("")
    return lines


def _document_section(index: int, record: Mapping[str, Any]) -> list[str]:
    heading = escape_markdown(format_value(document_label(record, index)))
    lines = [f"## {index}. {heading}", ""]
    if not record:
        lines.extend(["_No fields extracted._", ""])
        return lines
    lines.extend(["| Field | Value |", "| --- | --- |"])
    for column in collect_columns([record]):
        key_text = escape_markdown(column)
        value_text = escape_markdown(format_value(record.get(column)))
        lines.append(f"| {key_text} | {value_text} |")
    lines.append("")
    return lines
