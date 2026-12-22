"""Tests for backend.exports: CSV, JSONL, Markdown, HTML and the checksummed bundle."""
from __future__ import annotations

import hashlib
import html
import io
import json
import re
import zipfile
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable

import pytest

from backend.exports import (
    MANIFEST_NAME,
    BundleError,
    JsonlFormatError,
    JsonlWriter,
    build_bundle,
    build_rows,
    encode_record,
    escape_markdown,
    flatten_record,
    format_cell,
    iter_jsonl,
    neutralize_formula,
    parse_csv,
    read_jsonl,
    read_manifest,
    render_csv,
    render_html_report,
    render_markdown_report,
    verify_bundle,
    write_csv,
    write_jsonl,
)

SIGNING_KEY = b"0123456789abcdef-test-key"


def sample_records() -> list[dict[str, Any]]:
    return [
        {
            "document_id": "d-1",
            "filename": "invoice_001.pdf",
            "document_type": "invoice",
            "created_at": "2025-01-05",
            "fields": {"total_amount": Decimal("1200.50"), "currency": "INR"},
            "items": [{"sku": "A-1", "qty": 2}, {"sku": "B-2", "qty": 1}],
        },
        {
            "document_id": "d-2",
            "filename": "receipt.pdf",
            "document_type": "receipt",
            "fields": {"total_amount": Decimal("-45.00")},
            "tags": [],
        },
    ]


def rewrite_zip(path: Path, mutate: Callable[[dict[str, bytes]], None]) -> None:
    """Load every member of a zip, let the test mutate it, and write it back."""
    with zipfile.ZipFile(path) as archive:
        members = {name: archive.read(name) for name in archive.namelist()}
    mutate(members)
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)


# ---------------------------------------------------------------------------
# Flattening and cell formatting
# ---------------------------------------------------------------------------


def test_flatten_uses_dotted_names_and_list_indexes():
    flat = flatten_record(sample_records()[0])
    assert flat["fields.total_amount"] == Decimal("1200.50")
    assert flat["items.0.sku"] == "A-1"
    assert flat["items.1.qty"] == 1
    assert "items" not in flat


def test_empty_containers_become_blank_cells():
    flat = flatten_record({"tags": [], "meta": {}, "note": None})
    assert flat == {"tags": "", "meta": "", "note": None}


def test_flatten_detects_column_collisions_and_excessive_depth():
    with pytest.raises(ValueError):
        flatten_record({"a.b": 1, "a": {"b": 2}})
    deep: dict[str, Any] = {"leaf": 1}
    for _ in range(40):
        deep = {"n": deep}
    with pytest.raises(ValueError):
        flatten_record(deep)
    with pytest.raises(TypeError):
        flatten_record("not a mapping")  # type: ignore[arg-type]


def test_format_cell_handles_scalars():
    assert format_cell(None) == ""
    assert format_cell(True) == "true"
    assert format_cell(Decimal("-12.50")) == "-12.50"
    assert format_cell(float("nan")) == ""
    assert format_cell(date(2025, 3, 1)) == "2025-03-01"
    assert format_cell(datetime(2025, 3, 1, 9, 30)) == "2025-03-01T09:30:00"


# ---------------------------------------------------------------------------
# CSV: column order and injection protection
# ---------------------------------------------------------------------------


def test_columns_keep_first_seen_order_and_fill_gaps():
    header, rows = build_rows(sample_records())
    assert header == [
        "document_id",
        "filename",
        "document_type",
        "created_at",
        "fields.total_amount",
        "fields.currency",
        "items.0.sku",
        "items.0.qty",
        "items.1.sku",
        "items.1.qty",
        "tags",
    ]
    assert rows[1][header.index("created_at")] == ""
    assert rows[1][header.index("fields.total_amount")] == "-45.00"


def test_explicit_column_list_controls_order_and_subset():
    text, result = render_csv(sample_records(), columns=["filename", "fields.total_amount"])
    assert text.splitlines()[0] == "filename,fields.total_amount"
    assert result.columns == ("filename", "fields.total_amount")
    assert result.row_count == 2


def test_duplicate_columns_and_bad_delimiters_are_rejected():
    with pytest.raises(ValueError):
        render_csv(sample_records(), columns=["filename", "filename"])
    with pytest.raises(ValueError):
        render_csv(sample_records(), delimiter=";;")
    with pytest.raises(ValueError):
        render_csv(sample_records(), delimiter='"')


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("=HYPERLINK(\"http://evil\")", "'=HYPERLINK(\"http://evil\")"),
        ("+SUM(A1:A2)", "'+SUM(A1:A2)"),
        ("-2+3", "'-2+3"),
        ("@cmd", "'@cmd"),
        ("   =1+1", "'   =1+1"),
        ("\t=calc", "'\t=calc"),
        ("\r=calc", "'\r=calc"),
        ("plain text", "plain text"),
        ("", ""),
    ],
)
def test_formula_triggers_are_neutralised(raw: str, expected: str):
    assert neutralize_formula(raw) == expected
    assert format_cell(raw) == expected


def test_real_numbers_are_never_prefixed():
    assert format_cell(-5) == "-5"
    assert format_cell(Decimal("-0.75")) == "-0.75"
    assert format_cell(-2.5) == "-2.5"


def test_csv_injection_is_neutralised_in_values_and_headers():
    hostile = [{"=cmd|' /C calc'!A0": "x", "note": "=2+5", "amount": -10}]
    text, _ = render_csv(hostile)
    header_line, data_line = text.splitlines()[0], text.splitlines()[1]
    assert header_line.startswith("'=cmd")
    assert data_line.endswith(",-10")
    assert "'=2+5" in data_line
    rows = parse_csv(text)
    assert rows[0]["note"] == "'=2+5"


def test_csv_round_trip_preserves_commas_quotes_and_newlines():
    tricky = [{"text": 'say "hi", then\nleave', "n": 3}]
    text, _ = render_csv(tricky)
    parsed = parse_csv(text)
    assert parsed == [{"text": 'say "hi", then\nleave', "n": "3"}]


def test_parse_csv_handles_empty_and_short_rows():
    assert parse_csv("") == []
    assert parse_csv("a,b\n1\n\n2,3\n") == [{"a": "1", "b": ""}, {"a": "2", "b": "3"}]
    with pytest.raises(ValueError):
        parse_csv("a\n1,2\n")


def test_write_csv_to_disk(tmp_path: Path):
    target = tmp_path / "records.csv"
    result = write_csv(sample_records(), target)
    assert result.row_count == 2
    assert target.read_text(encoding="utf-8").startswith("document_id,filename,")


# ---------------------------------------------------------------------------
# JSON Lines
# ---------------------------------------------------------------------------


def test_jsonl_round_trip_with_checksum(tmp_path: Path):
    target = tmp_path / "records.jsonl"
    summary = write_jsonl(sample_records(), target)
    raw = target.read_bytes()
    assert summary.count == 2
    assert summary.bytes_written == len(raw)
    assert summary.sha256 == hashlib.sha256(raw).hexdigest()
    loaded = read_jsonl(target)
    assert loaded[0]["fields"]["total_amount"] == "1200.50"
    assert loaded[1]["filename"] == "receipt.pdf"


def test_jsonl_encoding_is_sorted_ascii_and_single_line():
    record = {"b": "naïve\u2028line\nbreak", "a": {"z": 1, "y": 2}}
    line = encode_record(record)
    assert line.endswith(b"\n")
    assert line.count(b"\n") == 1
    assert line.isascii()
    assert line.index(b'"a"') < line.index(b'"b"')
    assert json.loads(line.decode("ascii")) == record


def test_jsonl_serialises_dates_sets_paths_and_rejects_unknown_types():
    record = {
        "when": datetime(2025, 2, 1, 8, 0, tzinfo=UTC),
        "day": date(2025, 2, 1),
        "tags": {"b", "a"},
        "where": Path("/tmp/x"),
    }
    decoded = json.loads(encode_record(record))
    assert decoded["when"] == "2025-02-01T08:00:00+00:00"
    assert decoded["day"] == "2025-02-01"
    assert decoded["tags"] == ["a", "b"]
    assert decoded["where"] == str(Path("/tmp/x"))
    with pytest.raises(TypeError):
        encode_record({"bad": object()})
    with pytest.raises(TypeError):
        encode_record(["not", "a", "mapping"])  # type: ignore[arg-type]


def test_jsonl_reader_reports_line_numbers_and_can_skip():
    payload = b'{"ok": 1}\n\nnot json\n[1, 2]\n{"ok": 2}\n'
    with pytest.raises(JsonlFormatError, match="line 3"):
        list(iter_jsonl(io.BytesIO(payload)))
    kept = list(iter_jsonl(io.BytesIO(payload), skip_invalid=True))
    assert kept == [{"ok": 1}, {"ok": 2}]


def test_jsonl_reader_rejects_non_object_lines_by_default():
    with pytest.raises(JsonlFormatError, match="not a JSON object"):
        list(iter_jsonl(io.BytesIO(b"[1,2]\n")))


def test_jsonl_writer_context_with_file_object_keeps_handle_open():
    buffer = io.BytesIO()
    with JsonlWriter(buffer) as writer:
        assert writer.write_many(sample_records()) == 2
        assert writer.count == 2
    assert not buffer.closed
    assert buffer.getvalue().count(b"\n") == 2


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def test_markdown_escapes_table_breaking_characters():
    assert escape_markdown("a|b`c*d") == "a\\|b\\`c\\*d"
    assert escape_markdown("line one\nline two") == "line one<br>line two"
    assert escape_markdown("<script>") == "\\<script\\>"


def test_markdown_report_has_summary_and_sections():
    text = render_markdown_report(sample_records(), title="Monthly run")
    assert text.startswith("# Monthly run\n")
    assert "## Summary" in text
    assert "| 1 | invoice\\_001.pdf | invoice |" in text
    assert "### Documents by type" in text
    assert "| invoice | 1 |" in text
    assert "## 1. invoice\\_001.pdf" in text
    assert "| fields.total\\_amount | 1200.50 |" in text


def test_markdown_neutralises_hostile_document_content():
    hostile = [
        {
            "document_id": "x|y",
            "filename": "</table><img src=x onerror=alert(1)>",
            "document_type": "inv`oice",
            "note": "first line\nsecond | line",
        }
    ]
    text = render_markdown_report(hostile)
    assert "\nsecond | line" not in text
    assert "first line<br>second \\| line" in text
    assert "inv\\`oice" in text
    assert "\\<img src=x" in text
    assert not re.search(r"(?<!\\)<img", text)


def test_markdown_truncates_very_long_values_and_handles_empty_input():
    long_value = {"document_id": "d", "blob": "z" * 1000}
    text = render_markdown_report([long_value])
    assert "..." in text
    assert "z" * 1000 not in text
    empty = render_markdown_report([])
    assert "_No documents._" in empty


def test_markdown_generated_timestamp_is_optional():
    stamp = datetime(2025, 6, 1, 12, 0, tzinfo=UTC)
    assert "Generated: 2025-06-01T12:00:00+00:00" in render_markdown_report([], generated_at=stamp)
    assert "Generated" not in render_markdown_report([])


# ---------------------------------------------------------------------------
# HTML
# ---------------------------------------------------------------------------

HOSTILE_RECORDS: list[dict[str, Any]] = [
    {
        "document_id": '"><script>alert("id")</script>',
        "filename": "<img src=x onerror=alert(1)>.pdf",
        "document_type": "inv&oice'",
        "fields": {"<b>key</b>": "<script>steal()</script>", "quote": 'a" onmouseover="x'},
    }
]


def test_html_escapes_hostile_input_everywhere():
    page = render_html_report(HOSTILE_RECORDS, title="<em>title</em>")
    assert "<script>alert" not in page
    assert "<script>steal" not in page
    assert "<img src=x" not in page
    assert "onmouseover=\"x\"" not in page
    assert "&lt;script&gt;steal()&lt;/script&gt;" in page
    assert "&lt;em&gt;title&lt;/em&gt;" in page
    assert "inv&amp;oice&#x27;" in page
    assert "a&quot; onmouseover=&quot;x" in page


def test_html_is_self_contained_and_locked_down():
    page = render_html_report(sample_records())
    assert "Content-Security-Policy" in page
    assert html.escape("default-src 'none'") in page
    assert not re.search(r"<(script|link|iframe|object|embed)\b", page, re.IGNORECASE)
    assert not re.search(r'(src|href)="https?://', page, re.IGNORECASE)
    assert page.count("<section") == page.count("</section>") == 2


def test_html_summary_links_to_sections_and_handles_empty_input():
    page = render_html_report(sample_records())
    assert 'href="#doc-1"' in page
    assert 'id="doc-2"' in page
    assert '<p class="empty">No documents.</p>' in render_html_report([])


# ---------------------------------------------------------------------------
# Bundle: build, checksums and tamper detection
# ---------------------------------------------------------------------------


def test_bundle_contains_all_formats_and_a_matching_manifest(tmp_path: Path):
    target = tmp_path / "export.zip"
    manifest = build_bundle(sample_records(), target, generated_at=datetime(2025, 1, 1, tzinfo=UTC))
    assert manifest.record_count == 2
    names = {entry.name for entry in manifest.entries}
    assert names == {"records.csv", "records.jsonl", "report.md", "report.html"}
    report = verify_bundle(target)
    assert report.ok
    assert report.mismatched == () and report.missing == () and report.unexpected == ()
    assert set(report.checked) == names
    assert report.signature_valid is None


def test_bundle_is_byte_identical_for_identical_inputs(tmp_path: Path):
    stamp = datetime(2025, 3, 3, 3, 3, tzinfo=UTC)
    first = tmp_path / "a.zip"
    second = tmp_path / "b.zip"
    build_bundle(sample_records(), first, generated_at=stamp)
    build_bundle(sample_records(), second, generated_at=stamp)
    assert first.read_bytes() == second.read_bytes()


def test_bundle_subset_of_formats(tmp_path: Path):
    target = tmp_path / "subset.zip"
    manifest = build_bundle(sample_records(), target, formats=["csv", "jsonl"])
    assert [entry.name for entry in manifest.entries] == ["records.csv", "records.jsonl"]
    assert verify_bundle(target).ok


def test_bundle_rejects_bad_requests(tmp_path: Path):
    with pytest.raises(BundleError):
        build_bundle(sample_records(), tmp_path / "x.zip", formats=["pdf"])
    with pytest.raises(BundleError):
        build_bundle(sample_records(), tmp_path / "x.zip", formats=[])
    with pytest.raises(BundleError):
        build_bundle(sample_records(), tmp_path / "x.zip", signing_key=b"short")


def test_single_changed_byte_is_detected_and_named(tmp_path: Path):
    target = tmp_path / "export.zip"
    build_bundle(sample_records(), target)

    def flip(members: dict[str, bytes]) -> None:
        original = members["records.csv"]
        members["records.csv"] = original.replace(b"invoice", b"invoicX", 1)

    rewrite_zip(target, flip)
    report = verify_bundle(target)
    assert not report.ok
    assert report.mismatched == ("records.csv",)
    assert "report.md" in report.checked


def test_missing_and_unexpected_members_are_reported(tmp_path: Path):
    target = tmp_path / "export.zip"
    build_bundle(sample_records(), target)

    def drop_and_add(members: dict[str, bytes]) -> None:
        del members["report.html"]
        members["extra.txt"] = b"smuggled"

    rewrite_zip(target, drop_and_add)
    report = verify_bundle(target)
    assert not report.ok
    assert report.missing == ("report.html",)
    assert report.unexpected == ("extra.txt",)


def test_tampered_manifest_is_caught_by_signature(tmp_path: Path):
    target = tmp_path / "signed.zip"
    build_bundle(sample_records(), target, signing_key=SIGNING_KEY)

    def forge(members: dict[str, bytes]) -> None:
        data = json.loads(members[MANIFEST_NAME])
        data["record_count"] = 999
        members[MANIFEST_NAME] = json.dumps(data).encode("utf-8")

    rewrite_zip(target, forge)
    report = verify_bundle(target, signing_key=SIGNING_KEY)
    assert report.signature_valid is False
    assert not report.ok


def test_signature_with_correct_key_verifies_and_wrong_key_fails(tmp_path: Path):
    target = tmp_path / "signed.zip"
    build_bundle(sample_records(), target, signing_key=SIGNING_KEY)
    good = verify_bundle(target, signing_key=SIGNING_KEY)
    assert good.ok and good.signature_valid is True
    bad = verify_bundle(target, signing_key=b"another-key-entirely-here")
    assert not bad.ok and bad.signature_valid is False


def test_recomputed_checksums_still_fail_when_manifest_is_resigned_by_attacker(tmp_path: Path):
    target = tmp_path / "signed.zip"
    build_bundle(sample_records(), target, signing_key=SIGNING_KEY)

    def edit_and_rehash(members: dict[str, bytes]) -> None:
        members["records.csv"] = members["records.csv"].replace(b"receipt", b"refund", 1)
        manifest = json.loads(members[MANIFEST_NAME])
        for entry in manifest["files"]:
            if entry["name"] == "records.csv":
                entry["sha256"] = hashlib.sha256(members["records.csv"]).hexdigest()
                entry["size"] = len(members["records.csv"])
        members[MANIFEST_NAME] = json.dumps(manifest).encode("utf-8")

    rewrite_zip(target, edit_and_rehash)
    report = verify_bundle(target, signing_key=SIGNING_KEY)
    assert report.signature_valid is False
    assert not report.ok


def test_unsafe_member_names_in_manifest_are_flagged(tmp_path: Path):
    target = tmp_path / "evil.zip"
    build_bundle(sample_records(), target)

    def inject(members: dict[str, bytes]) -> None:
        manifest = json.loads(members[MANIFEST_NAME])
        manifest["files"].append({"name": "../escape.txt", "size": 1, "sha256": "00"})
        members[MANIFEST_NAME] = json.dumps(manifest).encode("utf-8")

    rewrite_zip(target, inject)
    report = verify_bundle(target)
    assert not report.ok
    assert any("unsafe member name" in message for message in report.errors)


def test_unreadable_bundles_raise_bundle_error(tmp_path: Path):
    not_zip = tmp_path / "plain.zip"
    not_zip.write_bytes(b"this is not a zip")
    with pytest.raises(BundleError):
        verify_bundle(not_zip)
    no_manifest = tmp_path / "empty.zip"
    with zipfile.ZipFile(no_manifest, "w") as archive:
        archive.writestr("records.csv", "a\n1\n")
    with pytest.raises(BundleError):
        verify_bundle(no_manifest)
    with pytest.raises(BundleError):
        read_manifest(no_manifest)


def test_manifest_round_trip_and_structural_validation(tmp_path: Path):
    target = tmp_path / "export.zip"
    built = build_bundle(sample_records(), target, generated_at=datetime(2025, 5, 5, tzinfo=UTC))
    loaded = read_manifest(target)
    assert loaded.record_count == built.record_count
    assert loaded.entries == built.entries
    assert loaded.created_at == "2025-05-05T00:00:00+00:00"

    def break_version(members: dict[str, bytes]) -> None:
        data = json.loads(members[MANIFEST_NAME])
        data["version"] = 99
        members[MANIFEST_NAME] = json.dumps(data).encode("utf-8")

    rewrite_zip(target, break_version)
    with pytest.raises(BundleError):
        read_manifest(target)


def test_bundle_text_reports_render_in_the_archive(tmp_path: Path):
    target = tmp_path / "export.zip"
    build_bundle(sample_records(), target, title="Quarterly")
    with zipfile.ZipFile(target) as archive:
        markdown = archive.read("report.md").decode("utf-8")
        html_text = archive.read("report.html").decode("utf-8")
        jsonl_lines = archive.read("records.jsonl").decode("ascii").splitlines()
    assert markdown.startswith("# Quarterly")
    assert "<h1>Quarterly</h1>" in html_text
    assert len(jsonl_lines) == 2


def test_write_jsonl_and_read_back_from_path(tmp_path: Path):
    target = tmp_path / "a.jsonl"
    write_jsonl([{"k": 1}, {"k": 2}], target)
    assert [row["k"] for row in iter_jsonl(target)] == [1, 2]
