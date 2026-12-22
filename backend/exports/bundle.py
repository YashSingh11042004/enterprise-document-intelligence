"""Zip bundle of all export formats, with a checksummed manifest.

A bundle contains ``records.csv``, ``records.jsonl``, ``report.md`` and
``report.html`` (any subset can be requested), plus ``manifest.json``. The
manifest lists each file's size and SHA-256. It can also carry an HMAC-SHA256
signature over those entries when a signing key is supplied, so an attacker
who edits a file and recomputes its checksum still fails verification.

Zip member timestamps are fixed, so the same records and ``generated_at`` value
always produce byte-identical bundles.

:func:`verify_bundle` checks the manifest against the archive and reports every
mismatch, missing file and unexpected file. It does not extract anything to disk.
"""
from __future__ import annotations

import hashlib
import hmac
import io
import json
import logging
import zipfile
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Final

from .csv_export import render_csv
from .html_report import render_html_report
from .jsonl_export import JsonlWriter
from .markdown_report import render_markdown_report

logger = logging.getLogger(__name__)

BUNDLE_FORMAT: Final[str] = "document-intelligence-export"
BUNDLE_VERSION: Final[int] = 1
MANIFEST_NAME: Final[str] = "manifest.json"
MIN_SIGNING_KEY_BYTES: Final[int] = 16
FIXED_ZIP_TIMESTAMP: Final[tuple[int, int, int, int, int, int]] = (2020, 1, 1, 0, 0, 0)

ARTIFACT_FILES: Final[dict[str, str]] = {
    "csv": "records.csv",
    "jsonl": "records.jsonl",
    "markdown": "report.md",
    "html": "report.html",
}
DEFAULT_FORMATS: Final[tuple[str, ...]] = tuple(ARTIFACT_FILES)


class BundleError(ValueError):
    """The bundle is unreadable, malformed, or the request is invalid."""


@dataclass(frozen=True)
class BundleEntry:
    """Checksum record for one file inside a bundle."""

    name: str
    size: int
    sha256: str

    def to_dict(self) -> dict[str, Any]:
        """Serialise the entry for the manifest."""
        return {"name": self.name, "size": self.size, "sha256": self.sha256}


@dataclass(frozen=True)
class BundleManifest:
    """Contents of ``manifest.json``."""

    record_count: int
    entries: tuple[BundleEntry, ...]
    created_at: str | None = None
    signature: str | None = None
    format: str = BUNDLE_FORMAT
    version: int = BUNDLE_VERSION

    def to_dict(self) -> dict[str, Any]:
        """Serialise the manifest into a JSON-ready dictionary."""
        data: dict[str, Any] = {
            "format": self.format,
            "version": self.version,
            "record_count": self.record_count,
            "created_at": self.created_at,
            "files": [entry.to_dict() for entry in self.entries],
        }
        if self.signature is not None:
            data["signature"] = self.signature
        return data

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BundleManifest:
        """Parse and structurally validate a manifest mapping.

        Raises:
            BundleError: If a required field is missing or has the wrong type.
        """
        if data.get("format") != BUNDLE_FORMAT:
            raise BundleError("manifest format is not recognised")
        if data.get("version") != BUNDLE_VERSION:
            raise BundleError(f"unsupported manifest version {data.get('version')!r}")
        files = data.get("files")
        if not isinstance(files, list):
            raise BundleError("manifest files must be a list")
        entries: list[BundleEntry] = []
        for item in files:
            if not isinstance(item, Mapping):
                raise BundleError("manifest file entries must be objects")
            name, size, digest = item.get("name"), item.get("size"), item.get("sha256")
            if not isinstance(name, str) or not isinstance(digest, str):
                raise BundleError("manifest file entry has invalid name or sha256")
            if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                raise BundleError("manifest file entry has invalid size")
            entries.append(BundleEntry(name=name, size=size, sha256=digest))
        record_count = data.get("record_count")
        if isinstance(record_count, bool) or not isinstance(record_count, int) or record_count < 0:
            raise BundleError("manifest record_count must be a non-negative integer")
        signature = data.get("signature")
        if signature is not None and not isinstance(signature, str):
            raise BundleError("manifest signature must be a string")
        created = data.get("created_at")
        return cls(
            record_count=record_count,
            entries=tuple(entries),
            created_at=created if isinstance(created, str) else None,
            signature=signature,
        )


@dataclass(frozen=True)
class VerificationReport:
    """Outcome of :func:`verify_bundle`.

    Attributes:
        ok: True when every checksum matches, no file is missing or unexpected,
            and any signature present was verified with the supplied key.
        checked: Names whose checksum was compared.
        mismatched: Names whose size or SHA-256 differs from the manifest.
        missing: Names listed in the manifest but absent from the archive.
        unexpected: Archive members that the manifest does not list.
        signature_valid: True or False when a signature was checked, None when
            the manifest is unsigned or no key was supplied.
        errors: Other problems, such as unsafe member names.
    """

    ok: bool
    checked: tuple[str, ...] = ()
    mismatched: tuple[str, ...] = ()
    missing: tuple[str, ...] = ()
    unexpected: tuple[str, ...] = ()
    signature_valid: bool | None = None
    errors: tuple[str, ...] = field(default_factory=tuple)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _signing_payload(entries: Iterable[BundleEntry], record_count: int) -> bytes:
    canonical = {
        "format": BUNDLE_FORMAT,
        "version": BUNDLE_VERSION,
        "record_count": record_count,
        "files": [entry.to_dict() for entry in entries],
    }
    return json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sign(key: bytes, entries: Iterable[BundleEntry], record_count: int) -> str:
    return hmac.new(key, _signing_payload(entries, record_count), hashlib.sha256).hexdigest()


def _validate_key(key: bytes | None) -> None:
    if key is not None and len(key) < MIN_SIGNING_KEY_BYTES:
        raise BundleError(f"signing key must be at least {MIN_SIGNING_KEY_BYTES} bytes")


def _render_artifacts(
    records: list[Mapping[str, Any]],
    formats: tuple[str, ...],
    title: str,
    generated_at: datetime | None,
) -> dict[str, bytes]:
    artifacts: dict[str, bytes] = {}
    if "csv" in formats:
        text, _ = render_csv(records)
        artifacts[ARTIFACT_FILES["csv"]] = text.encode("utf-8")
    if "jsonl" in formats:
        buffer = io.BytesIO()
        with JsonlWriter(buffer) as writer:
            writer.write_many(records)
        artifacts[ARTIFACT_FILES["jsonl"]] = buffer.getvalue()
    if "markdown" in formats:
        text = render_markdown_report(records, title=title, generated_at=generated_at)
        artifacts[ARTIFACT_FILES["markdown"]] = text.encode("utf-8")
    if "html" in formats:
        text = render_html_report(records, title=title, generated_at=generated_at)
        artifacts[ARTIFACT_FILES["html"]] = text.encode("utf-8")
    return artifacts


def build_bundle(
    records: Iterable[Mapping[str, Any]],
    output: str | Path,
    *,
    formats: Iterable[str] = DEFAULT_FORMATS,
    title: str = "Extraction export",
    generated_at: datetime | None = None,
    signing_key: bytes | None = None,
) -> BundleManifest:
    """Write a zip bundle and return its manifest.

    Args:
        records: Extraction records to export.
        output: Destination ``.zip`` path. Overwritten if it exists.
        formats: Subset of ``csv``, ``jsonl``, ``markdown``, ``html``.
        title: Title used in the Markdown and HTML reports.
        generated_at: Fixed timestamp for reproducible bundles.
        signing_key: Optional HMAC key of at least 16 bytes.

    Raises:
        BundleError: For an unknown format, an empty format list or a weak key.
    """
    requested = tuple(dict.fromkeys(formats))
    unknown = [name for name in requested if name not in ARTIFACT_FILES]
    if unknown:
        raise BundleError(f"unknown export format(s): {', '.join(unknown)}")
    if not requested:
        raise BundleError("at least one export format is required")
    _validate_key(signing_key)
    materialised = [dict(record) for record in records]
    artifacts = _render_artifacts(materialised, requested, title, generated_at)
    entries = tuple(
        BundleEntry(name=name, size=len(data), sha256=_sha256(data))
        for name, data in sorted(artifacts.items())
    )
    signature = _sign(signing_key, entries, len(materialised)) if signing_key is not None else None
    manifest = BundleManifest(
        record_count=len(materialised),
        entries=entries,
        created_at=generated_at.isoformat() if generated_at is not None else None,
        signature=signature,
    )
    manifest_bytes = json.dumps(manifest.to_dict(), sort_keys=True, indent=2).encode("utf-8")
    members = dict(artifacts)
    members[MANIFEST_NAME] = manifest_bytes
    target = Path(output)
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(members):
            info = zipfile.ZipInfo(name, date_time=FIXED_ZIP_TIMESTAMP)
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, members[name])
    logger.info("wrote bundle %s with %d file(s)", target.name, len(members))
    return manifest


def _read_members(path: Path) -> dict[str, bytes]:
    try:
        with zipfile.ZipFile(path) as archive:
            return {info.filename: archive.read(info.filename) for info in archive.infolist() if not info.is_dir()}
    except (zipfile.BadZipFile, OSError) as exc:
        raise BundleError(f"cannot read bundle {path.name}: {exc}") from exc


def read_manifest(path: str | Path) -> BundleManifest:
    """Load and validate the manifest of a bundle without checking file contents.

    Raises:
        BundleError: If the archive, manifest or its structure is invalid.
    """
    members = _read_members(Path(path))
    raw = members.get(MANIFEST_NAME)
    if raw is None:
        raise BundleError("bundle has no manifest.json")
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BundleError(f"manifest.json is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise BundleError("manifest.json must contain an object")
    return BundleManifest.from_dict(data)


def _is_safe_member_name(name: str) -> bool:
    return bool(name) and "/" not in name and "\\" not in name and name not in (".", "..")


def verify_bundle(path: str | Path, *, signing_key: bytes | None = None) -> VerificationReport:
    """Check a bundle's files against its manifest.

    Any single changed byte in a listed file is reported under ``mismatched``.
    When the manifest carries a signature and ``signing_key`` is supplied, the
    signature is recomputed and compared in constant time.

    Raises:
        BundleError: If the archive cannot be read or the manifest is malformed.
    """
    target = Path(path)
    members = _read_members(target)
    raw = members.get(MANIFEST_NAME)
    if raw is None:
        raise BundleError("bundle has no manifest.json")
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise BundleError(f"manifest.json is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise BundleError("manifest.json must contain an object")
    manifest = BundleManifest.from_dict(data)

    mismatched: list[str] = []
    missing: list[str] = []
    checked: list[str] = []
    errors: list[str] = []
    listed = {entry.name for entry in manifest.entries}
    for entry in manifest.entries:
        if not _is_safe_member_name(entry.name):
            errors.append(f"unsafe member name in manifest: {entry.name!r}")
            continue
        data_bytes = members.get(entry.name)
        if data_bytes is None:
            missing.append(entry.name)
            continue
        checked.append(entry.name)
        digest_ok = hmac.compare_digest(_sha256(data_bytes), entry.sha256)
        if not digest_ok or len(data_bytes) != entry.size:
            mismatched.append(entry.name)

    unexpected = sorted(name for name in members if name != MANIFEST_NAME and name not in listed)

    signature_valid: bool | None = None
    if manifest.signature is not None and signing_key is not None:
        _validate_key(signing_key)
        expected = _sign(signing_key, manifest.entries, manifest.record_count)
        signature_valid = hmac.compare_digest(expected, manifest.signature)
        if not signature_valid:
            errors.append("manifest signature does not match")

    ok = not (mismatched or missing or unexpected or errors) and signature_valid is not False
    if not ok:
        logger.warning("bundle %s failed verification", target.name)
    return VerificationReport(
        ok=ok,
        checked=tuple(checked),
        mismatched=tuple(mismatched),
        missing=tuple(missing),
        unexpected=tuple(unexpected),
        signature_valid=signature_valid,
        errors=tuple(errors),
    )
