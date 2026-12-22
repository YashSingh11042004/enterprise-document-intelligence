"""Applies redaction policies to text and to nested extraction results.

The redaction pipeline is:

1. Every detector scans the input and returns validated spans.
2. Spans whose entity type is disabled, whose confidence is below the policy
   threshold, or whose value is on the allow list are dropped.
3. Overlapping spans are resolved: the higher-priority entity wins, then the
   longer span, then the higher confidence.
4. Each surviving span is replaced according to its strategy:

   * ``full_mask``   ``4111111111111111`` becomes ``****************``
   * ``keep_last_4`` ``4111 1111 1111 1111`` becomes ``**** **** **** 1111``
   * ``token``       repeated values become ``[EMAIL_1]``, ``[EMAIL_2]`` ...
   * ``hash``        a keyed HMAC pseudonym such as ``[EMAIL:3f9a0c21b7de]``

The audit trail records offsets, entity type, strategy, replacement text and
detector name. It never contains the original value.
"""
from __future__ import annotations

import bisect
import hashlib
import hmac
import logging
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final

from .detectors import (
    ENTITY_AADHAAR,
    ENTITY_CREDIT_CARD,
    ENTITY_EMAIL,
    ENTITY_IBAN,
    ENTITY_PAN,
    ENTITY_PHONE,
    ENTITY_SSN,
    Detector,
    Span,
    default_detectors,
    literal_detector,
    priority_for,
)
from .policy import DEFAULT_POLICY_NAME, RedactionPolicy, Strategy

logger = logging.getLogger(__name__)

MIN_HASH_KEY_BYTES: Final[int] = 16
HASH_DIGEST_CHARS: Final[int] = 12
MASK_CHAR: Final[str] = "*"
KEEP_VISIBLE_CHARS: Final[int] = 4
_DIGIT_TYPES: Final[frozenset[str]] = frozenset(
    {ENTITY_PHONE, ENTITY_AADHAAR, ENTITY_CREDIT_CARD, ENTITY_SSN}
)
_COMPACT_TYPES: Final[frozenset[str]] = frozenset({ENTITY_IBAN, ENTITY_PAN})


class RedactionError(ValueError):
    """Raised when redaction cannot be performed with the given configuration."""


def normalize_value(entity_type: str, value: str) -> str:
    """Return a canonical form of ``value`` used to recognise repeats.

    Two spellings of the same identifier (``+91 98765 43210`` and
    ``+919876543210``) must map to the same token, so the canonical form strips
    separators and case.
    """
    if entity_type == ENTITY_EMAIL:
        return value.strip().casefold()
    if entity_type in _DIGIT_TYPES:
        return "".join(ch for ch in value if "0" <= ch <= "9")
    if entity_type in _COMPACT_TYPES:
        return "".join(value.split()).upper()
    return " ".join(value.split()).casefold()


def mask_full(value: str) -> str:
    """Replace every character with the mask character."""
    return MASK_CHAR * len(value)


def mask_keep_last(value: str, visible: int = KEEP_VISIBLE_CHARS) -> str:
    """Mask all but the last ``visible`` letters or digits.

    Separators such as spaces and dashes are preserved so the layout of the
    original identifier stays recognisable. Values with ``visible`` or fewer
    alphanumeric characters are fully masked.
    """
    if visible < 0:
        raise ValueError("visible must be non-negative")
    alnum_positions = [i for i, ch in enumerate(value) if ch.isalnum()]
    if len(alnum_positions) <= visible:
        return mask_full(value)
    keep = set(alnum_positions[len(alnum_positions) - visible :]) if visible else set()
    return "".join(
        ch if (i in keep or not ch.isalnum()) else MASK_CHAR for i, ch in enumerate(value)
    )


class TokenVault:
    """Assigns stable placeholders to repeated values within one document.

    The same canonical value always receives the same token, and each entity
    type numbers its tokens from 1 in order of first appearance. The vault keys
    values by SHA-256 digest so it never holds the raw identifier in a readable
    form.

    Pass one vault to several :meth:`Redactor.redact` calls to keep tokens
    consistent across the chunks or fields of a single document.
    """

    def __init__(self) -> None:
        self._tokens: dict[tuple[str, str], str] = {}
        self._next_index: Counter[str] = Counter()

    def __len__(self) -> int:
        """Number of distinct values seen so far."""
        return len(self._tokens)

    def token_for(self, entity_type: str, normalized: str) -> str:
        """Return the existing token for a value, or allocate a new one."""
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        key = (entity_type, digest)
        token = self._tokens.get(key)
        if token is None:
            self._next_index[entity_type] += 1
            token = f"[{entity_type}_{self._next_index[entity_type]}]"
            self._tokens[key] = token
        return token

    def distinct_counts(self) -> dict[str, int]:
        """Count distinct values per entity type."""
        counts: Counter[str] = Counter()
        for entity_type, _digest in self._tokens:
            counts[entity_type] += 1
        return dict(sorted(counts.items()))


@dataclass(frozen=True)
class AuditEntry:
    """A record of one replacement made during redaction.

    Attributes:
        entity_type: Entity type of the replaced span.
        start: Start offset in the original text (or the nested string).
        end: End offset in the original text (exclusive).
        strategy: Strategy name applied to the span.
        replacement: Text that now occupies the span.
        confidence: Detector confidence for the span.
        detector: Detector that produced the span.
        original_length: Length of the removed value. The value is not stored.
        path: Dotted location when the redaction came from a nested structure.
    """

    entity_type: str
    start: int
    end: int
    strategy: str
    replacement: str
    confidence: float
    detector: str
    original_length: int
    path: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialise the entry for JSON output."""
        return {
            "entity_type": self.entity_type,
            "start": self.start,
            "end": self.end,
            "strategy": self.strategy,
            "replacement": self.replacement,
            "confidence": self.confidence,
            "detector": self.detector,
            "original_length": self.original_length,
            "path": self.path,
        }


@dataclass(frozen=True)
class RedactionResult:
    """Output of :meth:`Redactor.redact`.

    Attributes:
        text: The redacted text.
        audit: One :class:`AuditEntry` per replacement, in document order.
    """

    text: str
    audit: tuple[AuditEntry, ...]

    @property
    def counts(self) -> dict[str, int]:
        """Replacements per entity type."""
        counter = Counter(entry.entity_type for entry in self.audit)
        return dict(sorted(counter.items()))

    @property
    def total(self) -> int:
        """Total number of replacements."""
        return len(self.audit)

    def audit_dicts(self) -> list[dict[str, Any]]:
        """Return the audit trail as JSON-ready dictionaries."""
        return [entry.to_dict() for entry in self.audit]


def resolve_overlaps(spans: Iterable[Span]) -> list[Span]:
    """Select a non-overlapping subset of spans.

    Spans are considered in order of entity priority, then length (longer
    first), then confidence (higher first), then start offset. A span is kept
    only if it does not overlap any span already kept. The result is sorted by
    start offset.
    """
    ordered = sorted(
        spans,
        key=lambda s: (-priority_for(s.entity_type), -s.length, -s.confidence, s.start, s.entity_type),
    )
    starts: list[int] = []
    accepted: list[Span] = []
    for span in ordered:
        index = bisect.bisect_left(starts, span.start)
        if index < len(accepted) and accepted[index].start < span.end:
            continue
        if index > 0 and accepted[index - 1].end > span.start:
            continue
        starts.insert(index, span.start)
        accepted.insert(index, span)
    return accepted


class Redactor:
    """Redacts text according to a :class:`RedactionPolicy`.

    Args:
        policy: Rules to apply. Defaults to the tokenise-everything policy.
        detectors: Detectors to run. Defaults to :func:`default_detectors`.
            Literal deny terms from the policy are added automatically.
        hash_key: Secret used by the ``hash`` strategy. Required only when a
            policy uses that strategy. Must be at least 16 bytes. Keep it
            constant across runs if pseudonyms must correlate between
            documents.

    Raises:
        RedactionError: If ``hash_key`` is too short.
    """

    def __init__(
        self,
        *,
        policy: RedactionPolicy | None = None,
        detectors: Sequence[Detector] | None = None,
        hash_key: bytes | None = None,
    ) -> None:
        self._policy = policy or RedactionPolicy(document_type=DEFAULT_POLICY_NAME)
        base = list(detectors) if detectors is not None else default_detectors()
        for term in self._policy.denied_terms:
            base.append(literal_detector(term.term, term.entity_type))
        self._detectors: list[Detector] = base
        if hash_key is not None and len(hash_key) < MIN_HASH_KEY_BYTES:
            raise RedactionError(f"hash_key must be at least {MIN_HASH_KEY_BYTES} bytes")
        self._hash_key = hash_key

    @property
    def policy(self) -> RedactionPolicy:
        """The policy this redactor applies."""
        return self._policy

    def find_spans(self, text: str) -> list[Span]:
        """Return the spans that would be redacted, after policy filtering."""
        candidates: list[Span] = []
        for detector in self._detectors:
            candidates.extend(detector.detect(text))
        kept: list[Span] = []
        for span in candidates:
            if not self._policy.is_enabled(span.entity_type):
                continue
            if span.confidence < self._policy.min_confidence_for(span.entity_type):
                continue
            if self._policy.is_allowed(span.value):
                continue
            kept.append(span)
        return resolve_overlaps(kept)

    def redact(self, text: str, *, vault: TokenVault | None = None) -> RedactionResult:
        """Redact a string.

        Args:
            text: Input text.
            vault: Token vault to reuse across several calls for one document.
                A fresh vault is created when omitted.

        Raises:
            TypeError: If ``text`` is not a string.
            RedactionError: If the hash strategy is needed but no key was given.
        """
        if not isinstance(text, str):
            raise TypeError("redact() expects a string")
        active_vault = vault if vault is not None else TokenVault()
        spans = self.find_spans(text)
        pieces: list[str] = []
        audit: list[AuditEntry] = []
        cursor = 0
        for span in spans:
            strategy = self._policy.strategy_for(span.entity_type)
            replacement = self._replacement(span, strategy, active_vault)
            pieces.append(text[cursor : span.start])
            pieces.append(replacement)
            audit.append(
                AuditEntry(
                    entity_type=span.entity_type,
                    start=span.start,
                    end=span.end,
                    strategy=strategy.value,
                    replacement=replacement,
                    confidence=span.confidence,
                    detector=span.detector,
                    original_length=span.length,
                )
            )
            cursor = span.end
        pieces.append(text[cursor:])
        result = RedactionResult(text="".join(pieces), audit=tuple(audit))
        logger.info(
            "redacted document_type=%s replacements=%d types=%s",
            self._policy.document_type,
            result.total,
            result.counts,
        )
        return result

    def redact_structure(self, value: Any, *, vault: TokenVault | None = None) -> tuple[Any, tuple[AuditEntry, ...]]:
        """Redact every string inside a nested dict/list structure.

        Dictionary keys are left untouched. Non-string scalars are returned as
        they are. The input is not modified; a new structure is returned.
        Audit entries carry a dotted ``path`` such as ``parties.0.email``.

        Returns:
            A tuple of the redacted structure and the combined audit trail.
        """
        active_vault = vault if vault is not None else TokenVault()
        audit: list[AuditEntry] = []
        redacted = self._walk(value, "", active_vault, audit)
        return redacted, tuple(audit)

    def _walk(self, node: Any, path: str, vault: TokenVault, audit: list[AuditEntry]) -> Any:
        if isinstance(node, str):
            result = self.redact(node, vault=vault)
            audit.extend(replace(entry, path=path) for entry in result.audit)
            return result.text
        if isinstance(node, Mapping):
            out: dict[Any, Any] = {}
            for key, child in node.items():
                child_path = f"{path}.{key}" if path else str(key)
                out[key] = self._walk(child, child_path, vault, audit)
            return out
        if isinstance(node, list | tuple):
            items = []
            for index, child in enumerate(node):
                child_path = f"{path}.{index}" if path else str(index)
                items.append(self._walk(child, child_path, vault, audit))
            return items if isinstance(node, list) else tuple(items)
        return node

    def _replacement(self, span: Span, strategy: Strategy, vault: TokenVault) -> str:
        if strategy is Strategy.FULL_MASK:
            return mask_full(span.value)
        if strategy is Strategy.KEEP_LAST_4:
            return mask_keep_last(span.value)
        normalized = normalize_value(span.entity_type, span.value)
        if strategy is Strategy.TOKEN:
            return vault.token_for(span.entity_type, normalized)
        if self._hash_key is None:
            raise RedactionError("the hash strategy requires a hash_key on the Redactor")
        digest = hmac.new(
            self._hash_key,
            f"{span.entity_type}\x1f{normalized}".encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()
        return f"[{span.entity_type}:{digest[:HASH_DIGEST_CHARS]}]"


def redact_text(text: str, policy: RedactionPolicy | None = None) -> str:
    """Convenience wrapper that returns only the redacted text."""
    return Redactor(policy=policy).redact(text).text


def summarize_audit(entries: Iterable[AuditEntry]) -> dict[str, int]:
    """Count audit entries per entity type, sorted by type name."""
    counter = Counter(entry.entity_type for entry in entries)
    return dict(sorted(counter.items()))
