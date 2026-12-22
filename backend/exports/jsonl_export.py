"""Streaming JSON Lines (JSONL) writer and reader.

JSONL stores one JSON object per line, so large exports can be written and
read without holding every record in memory. The writer keeps a running
SHA-256 of the bytes it has produced, which the bundle module uses for
checksums.

Encoding rules:

* Keys are sorted, so the same record always produces the same bytes.
* Output is pure ASCII (``ensure_ascii``). Non-ASCII characters are written as
  escapes, and a line can never contain an unescaped line break.
* ``Decimal`` is written as a string to keep money exact. ``date`` and
  ``datetime`` use ISO 8601. Sets are written as sorted lists.
"""
from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, BinaryIO, Final

logger = logging.getLogger(__name__)

MAX_LINE_BYTES: Final[int] = 16 * 1024 * 1024
_NEWLINE: Final[bytes] = b"\n"


class JsonlFormatError(ValueError):
    """A line in a JSONL source could not be decoded as a JSON object."""


def _json_default(value: Any) -> Any:
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, datetime | date):
        return value.isoformat()
    if isinstance(value, set | frozenset):
        return sorted(value, key=lambda item: (type(item).__name__, str(item)))
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"object of type {type(value).__name__} is not JSON serialisable")


def encode_record(record: Mapping[str, Any]) -> bytes:
    """Encode one record as a single JSONL line, including the trailing newline.

    Raises:
        TypeError: If the record is not a mapping or holds an unsupported type.
    """
    if not isinstance(record, Mapping):
        raise TypeError("JSONL records must be mappings")
    text = json.dumps(record, sort_keys=True, ensure_ascii=True, separators=(",", ":"), default=_json_default)
    return text.encode("ascii") + _NEWLINE


class JsonlWriter:
    """Writes records to a binary file object or path, one line at a time.

    Use as a context manager so the file is closed even when an error occurs.
    When given a path, the writer opens it in ``wb`` mode and closes it on exit.
    When given an open file object, the caller keeps ownership of it.
    """

    def __init__(self, target: str | Path | BinaryIO) -> None:
        self._owns_handle = isinstance(target, str | Path)
        self._handle: BinaryIO = open(target, "wb") if self._owns_handle else target  # noqa: SIM115
        self._digest = hashlib.sha256()
        self._count = 0
        self._bytes = 0

    @property
    def count(self) -> int:
        """Number of records written so far."""
        return self._count

    @property
    def bytes_written(self) -> int:
        """Total bytes written so far."""
        return self._bytes

    @property
    def sha256(self) -> str:
        """Hex SHA-256 of everything written so far."""
        return self._digest.hexdigest()

    def write(self, record: Mapping[str, Any]) -> None:
        """Append one record."""
        line = encode_record(record)
        self._handle.write(line)
        self._digest.update(line)
        self._count += 1
        self._bytes += len(line)

    def write_many(self, records: Iterable[Mapping[str, Any]]) -> int:
        """Append several records and return how many were written."""
        written = 0
        for record in records:
            self.write(record)
            written += 1
        return written

    def close(self) -> None:
        """Flush and, when the writer opened the file itself, close it."""
        self._handle.flush()
        if self._owns_handle:
            self._handle.close()

    def __enter__(self) -> JsonlWriter:
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()


@dataclass(frozen=True)
class JsonlSummary:
    """Result of :func:`write_jsonl`."""

    count: int
    bytes_written: int
    sha256: str


def write_jsonl(records: Iterable[Mapping[str, Any]], path: str | Path) -> JsonlSummary:
    """Write records to ``path`` and return a checksum summary."""
    with JsonlWriter(path) as writer:
        writer.write_many(records)
        summary = JsonlSummary(writer.count, writer.bytes_written, writer.sha256)
    logger.info("wrote %d JSONL record(s) to %s", summary.count, Path(path).name)
    return summary


def iter_jsonl(
    source: str | Path | BinaryIO,
    *,
    skip_invalid: bool = False,
) -> Iterator[dict[str, Any]]:
    """Stream records from a JSONL source.

    Blank lines are ignored. Each remaining line must be a JSON object.

    Args:
        source: File path or binary file object.
        skip_invalid: When True, malformed lines are logged and skipped instead
            of raising.

    Raises:
        JsonlFormatError: On a malformed line, a non-object line, or a line
            longer than :data:`MAX_LINE_BYTES`, unless ``skip_invalid`` is set.
    """
    if isinstance(source, str | Path):
        with open(source, "rb") as handle:
            yield from _iter_handle(handle, skip_invalid)
    else:
        yield from _iter_handle(source, skip_invalid)


def _iter_handle(handle: BinaryIO, skip_invalid: bool) -> Iterator[dict[str, Any]]:
    line_number = 0
    while True:
        raw = handle.readline(MAX_LINE_BYTES + 1)
        if not raw:
            return
        line_number += 1
        if len(raw) > MAX_LINE_BYTES:
            raise JsonlFormatError(f"line {line_number} exceeds {MAX_LINE_BYTES} bytes")
        stripped = raw.strip()
        if not stripped:
            continue
        try:
            value = json.loads(stripped.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            if skip_invalid:
                logger.warning("skipping malformed JSONL line %d: %s", line_number, exc)
                continue
            raise JsonlFormatError(f"line {line_number} is not valid JSON: {exc}") from exc
        if not isinstance(value, dict):
            if skip_invalid:
                logger.warning("skipping non-object JSONL line %d", line_number)
                continue
            raise JsonlFormatError(f"line {line_number} is not a JSON object")
        yield value


def read_jsonl(source: str | Path | BinaryIO, *, skip_invalid: bool = False) -> list[dict[str, Any]]:
    """Load every record from a JSONL source into a list."""
    return list(iter_jsonl(source, skip_invalid=skip_invalid))


def dumps_records(records: Iterable[Mapping[str, Any]]) -> bytes:
    """Encode several records into one JSONL byte string."""
    return b"".join(encode_record(record) for record in records)
