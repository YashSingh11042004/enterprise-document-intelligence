"""Flatten nested extraction records into CSV.

Nested dictionaries become dotted column names: ``{"parties": {"buyer": {"name": "A"}}}``
produces the column ``parties.buyer.name``. Lists use their index as the next
segment, so ``{"items": [{"sku": "X"}]}`` produces ``items.0.sku``.

Column order is deterministic. Columns appear in the order they are first seen
across the records, unless the caller passes an explicit ``columns`` list.

Cells that begin with ``=``, ``+``, ``-``, ``@``, a tab or a carriage return are
prefixed with an apostrophe. Spreadsheet applications would otherwise evaluate
them as formulas (CSV injection). Real numeric values are written unchanged, so
negative amounts still read as numbers.
"""
from __future__ import annotations

import csv
import io
import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Final

logger = logging.getLogger(__name__)

FORMULA_TRIGGERS: Final[tuple[str, ...]] = ("=", "+", "-", "@")
SEPARATOR: Final[str] = "."
MAX_FLATTEN_DEPTH: Final[int] = 32
_LEADING_WHITESPACE: Final[str] = " \t\r\n"


@dataclass(frozen=True)
class CsvResult:
    """Summary of a CSV export.

    Attributes:
        row_count: Number of data rows written, excluding the header.
        columns: Column names in output order.
    """

    row_count: int
    columns: tuple[str, ...]


def flatten_record(record: Mapping[str, Any], *, sep: str = SEPARATOR) -> dict[str, Any]:
    """Flatten a nested mapping into a single level with dotted keys.

    Empty dicts and lists become a single empty-string column so the field is
    still visible in the export.

    Raises:
        ValueError: If two different paths produce the same column name, or the
            structure is nested deeper than :data:`MAX_FLATTEN_DEPTH`.
    """
    if not isinstance(record, Mapping):
        raise TypeError("record must be a mapping")
    flat: dict[str, Any] = {}

    def walk(node: Any, prefix: str, depth: int) -> None:
        if depth > MAX_FLATTEN_DEPTH:
            raise ValueError(f"record nested deeper than {MAX_FLATTEN_DEPTH} levels")
        if isinstance(node, Mapping) and node:
            for key, child in node.items():
                segment = str(key)
                walk(child, f"{prefix}{sep}{segment}" if prefix else segment, depth + 1)
            return
        if isinstance(node, list | tuple) and node:
            for index, child in enumerate(node):
                segment = str(index)
                walk(child, f"{prefix}{sep}{segment}" if prefix else segment, depth + 1)
            return
        if isinstance(node, Mapping | list | tuple):
            if not prefix:
                return
            node = ""
        if prefix in flat:
            raise ValueError(f"column name collision on {prefix!r}")
        flat[prefix] = node

    walk(record, "", 0)
    return flat


def neutralize_formula(text: str) -> str:
    """Prefix ``text`` with an apostrophe when a spreadsheet would read it as a formula."""
    stripped = text.lstrip(_LEADING_WHITESPACE)
    if text[:1] in ("\t", "\r") or (stripped and stripped[0] in FORMULA_TRIGGERS):
        return "'" + text
    return text


def format_cell(value: Any) -> str:
    """Render a single value as CSV cell text with formula protection applied."""
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return "" if math.isnan(value) else str(value)
    if isinstance(value, int | Decimal):
        return str(value)
    if isinstance(value, datetime | date):
        return value.isoformat()
    return neutralize_formula(str(value))


def collect_columns(flat_rows: Iterable[Mapping[str, Any]]) -> list[str]:
    """Return every column name in first-seen order across the rows."""
    seen: dict[str, None] = {}
    for row in flat_rows:
        for key in row:
            seen.setdefault(key, None)
    return list(seen)


def _validate_columns(columns: Sequence[str]) -> list[str]:
    cleaned = list(columns)
    if len(set(cleaned)) != len(cleaned):
        raise ValueError("columns must be unique")
    return cleaned


def build_rows(
    records: Iterable[Mapping[str, Any]],
    *,
    columns: Sequence[str] | None = None,
) -> tuple[list[str], list[list[str]]]:
    """Flatten records and format every cell.

    Returns:
        ``(header, rows)`` where every cell is already formatted text. Header
        names are also protected against formula injection.
    """
    flat_rows = [flatten_record(record) for record in records]
    if columns is None:
        names = collect_columns(flat_rows)
    else:
        names = _validate_columns(columns)
    header = [neutralize_formula(name) for name in names]
    rows = [[format_cell(row.get(name)) for name in names] for row in flat_rows]
    return header, rows


def render_csv(
    records: Iterable[Mapping[str, Any]],
    *,
    columns: Sequence[str] | None = None,
    delimiter: str = ",",
) -> tuple[str, CsvResult]:
    """Render records as CSV text.

    Args:
        records: Nested extraction records.
        columns: Optional explicit column list (dotted names). Columns not
            present in a record are written as empty cells.
        delimiter: Single-character field separator.

    Raises:
        ValueError: For an invalid delimiter or duplicate column names.
    """
    if len(delimiter) != 1 or delimiter in ("\n", "\r", '"'):
        raise ValueError("delimiter must be a single character other than newline or quote")
    header, rows = build_rows(records, columns=columns)
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, delimiter=delimiter, quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue(), CsvResult(row_count=len(rows), columns=tuple(header))


def write_csv(
    records: Iterable[Mapping[str, Any]],
    path: str | Path,
    *,
    columns: Sequence[str] | None = None,
    delimiter: str = ",",
) -> CsvResult:
    """Write records to ``path`` as UTF-8 CSV and return a summary."""
    text, result = render_csv(records, columns=columns, delimiter=delimiter)
    target = Path(path)
    target.write_bytes(text.encode("utf-8"))
    logger.info("wrote %d CSV row(s) with %d column(s)", result.row_count, len(result.columns))
    return result


def parse_csv(text: str, *, delimiter: str = ",") -> list[dict[str, str]]:
    """Parse CSV text produced by :func:`render_csv` back into dictionaries.

    Raises:
        ValueError: If a data row has more cells than the header.
    """
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    try:
        header = next(reader)
    except StopIteration:
        return []
    parsed: list[dict[str, str]] = []
    for line_number, cells in enumerate(reader, start=2):
        if not cells:
            continue
        if len(cells) > len(header):
            raise ValueError(f"row {line_number} has more cells than the header")
        padded = cells + [""] * (len(header) - len(cells))
        parsed.append(dict(zip(header, padded, strict=True)))
    return parsed
