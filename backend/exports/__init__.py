"""Export extraction records as CSV, JSON Lines, Markdown and HTML, bundled with checksums.

* :func:`render_csv` / :func:`write_csv` flatten nested records with formula-injection protection.
* :class:`JsonlWriter` / :func:`iter_jsonl` stream records one JSON object per line.
* :func:`render_markdown_report` and :func:`render_html_report` build human-readable reports.
* :func:`build_bundle` / :func:`verify_bundle` package the files with a SHA-256 manifest.
"""
from .bundle import (
    ARTIFACT_FILES,
    BUNDLE_FORMAT,
    BUNDLE_VERSION,
    DEFAULT_FORMATS,
    MANIFEST_NAME,
    BundleEntry,
    BundleError,
    BundleManifest,
    VerificationReport,
    build_bundle,
    read_manifest,
    verify_bundle,
)
from .csv_export import (
    CsvResult,
    build_rows,
    collect_columns,
    flatten_record,
    format_cell,
    neutralize_formula,
    parse_csv,
    render_csv,
    write_csv,
)
from .html_report import CONTENT_SECURITY_POLICY, render_html_report
from .jsonl_export import (
    JsonlFormatError,
    JsonlSummary,
    JsonlWriter,
    dumps_records,
    encode_record,
    iter_jsonl,
    read_jsonl,
    write_jsonl,
)
from .markdown_report import escape_markdown, format_value, render_markdown_report

__all__ = [
    "ARTIFACT_FILES",
    "BUNDLE_FORMAT",
    "BUNDLE_VERSION",
    "CONTENT_SECURITY_POLICY",
    "DEFAULT_FORMATS",
    "MANIFEST_NAME",
    "BundleEntry",
    "BundleError",
    "BundleManifest",
    "CsvResult",
    "JsonlFormatError",
    "JsonlSummary",
    "JsonlWriter",
    "VerificationReport",
    "build_bundle",
    "build_rows",
    "collect_columns",
    "dumps_records",
    "encode_record",
    "escape_markdown",
    "flatten_record",
    "format_cell",
    "format_value",
    "iter_jsonl",
    "neutralize_formula",
    "parse_csv",
    "read_jsonl",
    "read_manifest",
    "render_csv",
    "render_html_report",
    "render_markdown_report",
    "verify_bundle",
    "write_csv",
    "write_jsonl",
]
