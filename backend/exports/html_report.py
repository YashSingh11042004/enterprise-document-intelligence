"""Render extraction records as a self-contained HTML report.

The output is one HTML file with inline CSS and no scripts, images, fonts or
other external references. It can be opened offline or attached to an e-mail.

Every value is passed through :func:`html.escape` with ``quote=True`` before it
is placed in the document, so hostile input cannot inject markup or attributes.
The page also carries a restrictive Content-Security-Policy meta tag that blocks
scripts and any external loads should the file be edited later.

Anchor ids are generated from list positions and never from record content.
"""
from __future__ import annotations

import html
from collections import Counter
from collections.abc import Iterable, Mapping
from datetime import datetime
from typing import Any, Final

from .csv_export import collect_columns, flatten_record
from .markdown_report import document_label, document_type, format_value

CONTENT_SECURITY_POLICY: Final[str] = (
    "default-src 'none'; style-src 'unsafe-inline'; img-src data:; base-uri 'none'; form-action 'none'"
)

_CSS: Final[str] = """
body { font-family: system-ui, sans-serif; margin: 2rem; color: #1f2933; background: #ffffff; }
h1 { font-size: 1.6rem; margin-bottom: 0.25rem; }
h2 { font-size: 1.15rem; margin-top: 2rem; border-bottom: 1px solid #d9e2ec; padding-bottom: 0.25rem; }
.meta { color: #52606d; font-size: 0.9rem; }
table { border-collapse: collapse; width: 100%; margin-top: 0.75rem; }
th, td { border: 1px solid #d9e2ec; padding: 0.4rem 0.6rem; text-align: left; vertical-align: top; }
th { background: #f0f4f8; font-weight: 600; }
td { white-space: pre-wrap; word-break: break-word; }
td.key, th.key { width: 30%; font-family: ui-monospace, monospace; font-size: 0.85rem; }
.empty { color: #7b8794; font-style: italic; }
footer { margin-top: 2rem; color: #7b8794; font-size: 0.8rem; }
""".strip()


def _e(value: Any) -> str:
    """Escape any value for use in HTML text or a quoted attribute."""
    return html.escape("" if value is None else str(value), quote=True)


def render_html_report(
    records: Iterable[Mapping[str, Any]],
    *,
    title: str = "Extraction report",
    generated_at: datetime | None = None,
) -> str:
    """Build a self-contained HTML document from extraction records.

    Args:
        records: Nested extraction records. Each record is flattened for display.
        title: Document title and heading.
        generated_at: Optional timestamp shown in the header. Use a fixed value
            for reproducible output.
    """
    flat_records = [flatten_record(record) for record in records]
    parts: list[str] = [
        "<!DOCTYPE html>",
        '<html lang="en">',
        "<head>",
        '<meta charset="utf-8">',
        f'<meta http-equiv="Content-Security-Policy" content="{_e(CONTENT_SECURITY_POLICY)}">',
        '<meta name="referrer" content="no-referrer">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        f"<title>{_e(title)}</title>",
        f"<style>{_CSS}</style>",
        "</head>",
        "<body>",
        f"<h1>{_e(title)}</h1>",
    ]
    if generated_at is not None:
        parts.append(f'<p class="meta">Generated: {_e(generated_at.isoformat())}</p>')
    if not flat_records:
        parts.append('<p class="empty">No documents.</p>')
    else:
        parts.extend(_summary_table(flat_records))
        parts.extend(_document_sections(flat_records))
    parts.extend([f"<footer>{len(flat_records)} document(s)</footer>", "</body>", "</html>"])
    return "\n".join(parts) + "\n"


def _summary_table(flat_records: list[dict[str, Any]]) -> list[str]:
    rows = [
        "<h2>Summary</h2>",
        "<table>",
        "<thead><tr><th>#</th><th>Document</th><th>Type</th><th>Fields</th></tr></thead>",
        "<tbody>",
    ]
    for index, record in enumerate(flat_records, start=1):
        label = format_value(document_label(record, index))
        doc_type = format_value(document_type(record))
        rows.append(
            f'<tr><td>{index}</td><td><a href="#doc-{index}">{_e(label)}</a></td>'
            f"<td>{_e(doc_type)}</td><td>{len(record)}</td></tr>"
        )
    rows.extend(["</tbody>", "</table>"])
    counts = Counter(document_type(record) for record in flat_records)
    rows.extend(["<h2>Documents by type</h2>", "<table>", "<thead><tr><th>Type</th><th>Documents</th></tr></thead>", "<tbody>"])
    for doc_type, total in sorted(counts.items()):
        rows.append(f"<tr><td>{_e(format_value(doc_type))}</td><td>{total}</td></tr>")
    rows.extend(["</tbody>", "</table>"])
    return rows


def _document_sections(flat_records: list[dict[str, Any]]) -> list[str]:
    sections: list[str] = []
    for index, record in enumerate(flat_records, start=1):
        label = format_value(document_label(record, index))
        sections.append(f'<section id="doc-{index}">')
        sections.append(f"<h2>{index}. {_e(label)}</h2>")
        if not record:
            sections.append('<p class="empty">No fields extracted.</p>')
        else:
            sections.append("<table>")
            sections.append('<thead><tr><th class="key">Field</th><th>Value</th></tr></thead>')
            sections.append("<tbody>")
            for column in collect_columns([record]):
                value = format_value(record.get(column))
                sections.append(f'<tr><th class="key" scope="row">{_e(column)}</th><td>{_e(value)}</td></tr>')
            sections.append("</tbody>")
            sections.append("</table>")
        sections.append("</section>")
    return sections
