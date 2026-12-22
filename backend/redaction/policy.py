"""Per-document-type redaction policies.

A :class:`RedactionPolicy` answers four questions for a document type:

* Is a given entity type redacted at all?
* Which masking strategy applies to it?
* What minimum detector confidence is required?
* Which literal values are allowed through untouched (allow list), and which
  literal terms must always be redacted (deny list)?

Policies can be built in code, loaded from a plain dictionary with strict
validation (:meth:`RedactionPolicy.from_dict`), serialised back with
:meth:`RedactionPolicy.to_dict`, and collected in a :class:`PolicyRegistry`.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Final

from .detectors import (
    ENTITY_AADHAAR,
    ENTITY_CREDIT_CARD,
    ENTITY_EMAIL,
    ENTITY_IBAN,
    ENTITY_IPV4,
    ENTITY_PAN,
    ENTITY_PHONE,
    ENTITY_SSN,
    KNOWN_ENTITY_TYPES,
)

logger = logging.getLogger(__name__)

DEFAULT_POLICY_NAME: Final[str] = "default"
MAX_DENY_TERMS: Final[int] = 500
MAX_ALLOW_VALUES: Final[int] = 500
MAX_TERM_LENGTH: Final[int] = 200

_DOCUMENT_TYPE_RE: Final[re.Pattern[str]] = re.compile(r"[a-z0-9][a-z0-9_\-]{0,63}")
_CUSTOM_ENTITY_RE: Final[re.Pattern[str]] = re.compile(r"[A-Z][A-Z0-9_]{1,31}")
_TOP_LEVEL_KEYS: Final[frozenset[str]] = frozenset(
    {"document_type", "description", "default_strategy", "rules", "allow", "deny"}
)
_RULE_KEYS: Final[frozenset[str]] = frozenset({"entity_type", "enabled", "strategy", "min_confidence"})
_DENY_KEYS: Final[frozenset[str]] = frozenset({"term", "entity_type"})
_DEFAULT_CUSTOM_ENTITY: Final[str] = "CUSTOM"


class PolicyError(ValueError):
    """Raised when a policy definition is malformed."""


class Strategy(str, Enum):
    """How a matched value is replaced in the output text.

    * ``FULL_MASK``: every character becomes ``*``.
    * ``KEEP_LAST_4``: only the last four letters or digits stay visible.
    * ``TOKEN``: a stable placeholder such as ``[EMAIL_1]`` per distinct value.
    * ``HASH``: a keyed HMAC pseudonym such as ``[EMAIL:3f9a...]``.
    """

    FULL_MASK = "full_mask"
    KEEP_LAST_4 = "keep_last_4"
    TOKEN = "token"
    HASH = "hash"


def parse_strategy(value: Strategy | str) -> Strategy:
    """Convert a strategy name or enum member into a :class:`Strategy`.

    Raises:
        PolicyError: If the name is not a known strategy.
    """
    if isinstance(value, Strategy):
        return value
    if isinstance(value, str):
        try:
            return Strategy(value.strip().lower())
        except ValueError:
            pass
    allowed = ", ".join(s.value for s in Strategy)
    raise PolicyError(f"unknown strategy {value!r}; expected one of: {allowed}")


def validate_entity_type(entity_type: str) -> str:
    """Return ``entity_type`` if it is a built-in or a custom upper-case type.

    Raises:
        PolicyError: If the name is neither built in nor a valid custom name.
    """
    if entity_type in KNOWN_ENTITY_TYPES:
        return entity_type
    if _CUSTOM_ENTITY_RE.fullmatch(entity_type):
        return entity_type
    raise PolicyError(
        f"invalid entity type {entity_type!r}: use a built-in type or an upper-case name "
        "such as CUSTOMER_ID"
    )


def loose_form(value: str) -> str:
    """Normalise a value for allow-list comparison.

    Whitespace, dashes and case are ignored, so ``"+91 98765-43210"`` and
    ``"+919876543210"`` compare equal.
    """
    return re.sub(r"[\s\-]", "", value).casefold()


@dataclass(frozen=True)
class EntityRule:
    """Redaction settings for one entity type.

    Attributes:
        entity_type: Built-in or custom entity type name.
        enabled: When False, spans of this type are left untouched.
        strategy: Masking strategy used when the type is redacted.
        min_confidence: Spans scoring below this value are ignored.
    """

    entity_type: str
    enabled: bool = True
    strategy: Strategy = Strategy.TOKEN
    min_confidence: float = 0.0

    def __post_init__(self) -> None:
        validate_entity_type(self.entity_type)
        if not 0.0 <= self.min_confidence <= 1.0:
            raise PolicyError("min_confidence must be between 0 and 1")

    def to_dict(self) -> dict[str, Any]:
        """Serialise the rule into a plain dictionary."""
        return {
            "entity_type": self.entity_type,
            "enabled": self.enabled,
            "strategy": self.strategy.value,
            "min_confidence": self.min_confidence,
        }


@dataclass(frozen=True)
class DeniedTerm:
    """A literal string that must always be redacted for a document type."""

    term: str
    entity_type: str = _DEFAULT_CUSTOM_ENTITY

    def __post_init__(self) -> None:
        if not self.term or not self.term.strip():
            raise PolicyError("denied term must not be blank")
        if len(self.term) > MAX_TERM_LENGTH:
            raise PolicyError(f"denied term longer than {MAX_TERM_LENGTH} characters")
        validate_entity_type(self.entity_type)

    def to_dict(self) -> dict[str, str]:
        """Serialise the term into a plain dictionary."""
        return {"term": self.term, "entity_type": self.entity_type}


@dataclass(frozen=True)
class RedactionPolicy:
    """The complete redaction configuration for one document type.

    Entity types without an explicit rule use ``default_strategy`` and are
    enabled. Allowed values are exempt from redaction for every entity type.
    """

    document_type: str
    rules: tuple[EntityRule, ...] = ()
    default_strategy: Strategy = Strategy.TOKEN
    allowed_values: frozenset[str] = frozenset()
    denied_terms: tuple[DeniedTerm, ...] = ()
    description: str = ""
    _loose_allowed: frozenset[str] = field(init=False, repr=False, compare=False, default=frozenset())

    def __post_init__(self) -> None:
        if not _DOCUMENT_TYPE_RE.fullmatch(self.document_type):
            raise PolicyError(f"invalid document_type {self.document_type!r}")
        seen: set[str] = set()
        for rule in self.rules:
            if rule.entity_type in seen:
                raise PolicyError(f"duplicate rule for entity type {rule.entity_type}")
            seen.add(rule.entity_type)
        if len(self.denied_terms) > MAX_DENY_TERMS:
            raise PolicyError(f"too many denied terms (limit {MAX_DENY_TERMS})")
        if len(self.allowed_values) > MAX_ALLOW_VALUES:
            raise PolicyError(f"too many allowed values (limit {MAX_ALLOW_VALUES})")
        loose_allowed = frozenset(loose_form(v) for v in self.allowed_values if v.strip())
        denied_loose = {loose_form(t.term) for t in self.denied_terms}
        conflicts = sorted(loose_allowed & denied_loose)
        if conflicts:
            raise PolicyError(f"terms cannot be both allowed and denied: {len(conflicts)} conflict(s)")
        object.__setattr__(self, "_loose_allowed", loose_allowed)

    def rule_for(self, entity_type: str) -> EntityRule:
        """Return the explicit rule for a type, or an implicit default rule."""
        for rule in self.rules:
            if rule.entity_type == entity_type:
                return rule
        return EntityRule(entity_type=entity_type, enabled=True, strategy=self.default_strategy)

    def is_enabled(self, entity_type: str) -> bool:
        """Return True when spans of ``entity_type`` should be redacted."""
        return self.rule_for(entity_type).enabled

    def strategy_for(self, entity_type: str) -> Strategy:
        """Return the masking strategy for ``entity_type``."""
        return self.rule_for(entity_type).strategy

    def min_confidence_for(self, entity_type: str) -> float:
        """Return the minimum confidence required for ``entity_type``."""
        return self.rule_for(entity_type).min_confidence

    def is_allowed(self, value: str) -> bool:
        """Return True when ``value`` is on the allow list."""
        return loose_form(value) in self._loose_allowed

    def to_dict(self) -> dict[str, Any]:
        """Serialise the policy into a dictionary accepted by :meth:`from_dict`."""
        return {
            "document_type": self.document_type,
            "description": self.description,
            "default_strategy": self.default_strategy.value,
            "rules": [rule.to_dict() for rule in self.rules],
            "allow": sorted(self.allowed_values),
            "deny": [term.to_dict() for term in self.denied_terms],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RedactionPolicy:
        """Build and validate a policy from a plain mapping.

        Expected shape::

            {
              "document_type": "invoice",
              "description": "optional text",
              "default_strategy": "token",
              "rules": [{"entity_type": "EMAIL", "strategy": "hash"}],
              "allow": ["support@example.com"],
              "deny": [{"term": "Project Falcon", "entity_type": "PROJECT"}]
            }

        Raises:
            PolicyError: For unknown keys, wrong types, invalid values or conflicts.
        """
        if not isinstance(data, Mapping):
            raise PolicyError("policy definition must be a mapping")
        unknown = set(data) - _TOP_LEVEL_KEYS
        if unknown:
            raise PolicyError(f"unknown policy keys: {', '.join(sorted(map(str, unknown)))}")
        if "document_type" not in data:
            raise PolicyError("document_type is required")
        document_type = _require_str(data["document_type"], "document_type")
        description = _optional_str(data.get("description", ""), "description")
        default_strategy = parse_strategy(data.get("default_strategy", Strategy.TOKEN.value))
        rules = tuple(_rule_from_dict(item) for item in _list_of(data.get("rules", []), "rules"))
        allowed = _allow_from_value(data.get("allow", []))
        denied = tuple(_deny_from_dict(item) for item in _list_of(data.get("deny", []), "deny"))
        policy = cls(
            document_type=document_type,
            rules=rules,
            default_strategy=default_strategy,
            allowed_values=allowed,
            denied_terms=denied,
            description=description,
        )
        logger.debug("loaded policy %s with %d rule(s)", document_type, len(rules))
        return policy


def _require_str(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise PolicyError(f"{label} must be a non-empty string")
    return value.strip()


def _optional_str(value: Any, label: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise PolicyError(f"{label} must be a string")
    return value.strip()


def _list_of(value: Any, label: str) -> list[Any]:
    if not isinstance(value, list | tuple):
        raise PolicyError(f"{label} must be a list")
    return list(value)


def _allow_from_value(value: Any) -> frozenset[str]:
    items = _list_of(value, "allow")
    cleaned: set[str] = set()
    for item in items:
        if not isinstance(item, str) or not item.strip():
            raise PolicyError("allow entries must be non-empty strings")
        if len(item) > MAX_TERM_LENGTH:
            raise PolicyError(f"allow entry longer than {MAX_TERM_LENGTH} characters")
        cleaned.add(item.strip())
    return frozenset(cleaned)


def _rule_from_dict(item: Any) -> EntityRule:
    if not isinstance(item, Mapping):
        raise PolicyError("each rule must be a mapping")
    unknown = set(item) - _RULE_KEYS
    if unknown:
        raise PolicyError(f"unknown rule keys: {', '.join(sorted(map(str, unknown)))}")
    if "entity_type" not in item:
        raise PolicyError("rule entity_type is required")
    entity_type = validate_entity_type(_require_str(item["entity_type"], "entity_type"))
    enabled = item.get("enabled", True)
    if not isinstance(enabled, bool):
        raise PolicyError("rule enabled must be a boolean")
    strategy = parse_strategy(item.get("strategy", Strategy.TOKEN.value))
    min_conf = item.get("min_confidence", 0.0)
    if isinstance(min_conf, bool) or not isinstance(min_conf, int | float):
        raise PolicyError("rule min_confidence must be a number")
    return EntityRule(
        entity_type=entity_type,
        enabled=enabled,
        strategy=strategy,
        min_confidence=float(min_conf),
    )


def _deny_from_dict(item: Any) -> DeniedTerm:
    if not isinstance(item, Mapping):
        raise PolicyError("each deny entry must be a mapping")
    unknown = set(item) - _DENY_KEYS
    if unknown:
        raise PolicyError(f"unknown deny keys: {', '.join(sorted(map(str, unknown)))}")
    if "term" not in item:
        raise PolicyError("deny entry term is required")
    term = item["term"]
    if not isinstance(term, str):
        raise PolicyError("deny term must be a string")
    entity_type = item.get("entity_type", _DEFAULT_CUSTOM_ENTITY)
    if not isinstance(entity_type, str):
        raise PolicyError("deny entity_type must be a string")
    return DeniedTerm(term=term.strip(), entity_type=entity_type)


def _built_in_policies() -> dict[str, RedactionPolicy]:
    """Construct the policies shipped with the service."""
    return {
        DEFAULT_POLICY_NAME: RedactionPolicy(
            document_type=DEFAULT_POLICY_NAME,
            description="Tokenise every identifier type.",
            default_strategy=Strategy.TOKEN,
        ),
        "invoice": RedactionPolicy(
            document_type="invoice",
            description="Keep card and account tails for reconciliation; tokenise contacts.",
            rules=(
                EntityRule(ENTITY_CREDIT_CARD, strategy=Strategy.KEEP_LAST_4, min_confidence=0.8),
                EntityRule(ENTITY_IBAN, strategy=Strategy.KEEP_LAST_4),
                EntityRule(ENTITY_PAN, strategy=Strategy.FULL_MASK),
                EntityRule(ENTITY_AADHAAR, strategy=Strategy.FULL_MASK),
                EntityRule(ENTITY_IPV4, enabled=False),
            ),
        ),
        "resume": RedactionPolicy(
            document_type="resume",
            description="Mask government identifiers outright; keep contact tokens.",
            rules=(
                EntityRule(ENTITY_AADHAAR, strategy=Strategy.FULL_MASK),
                EntityRule(ENTITY_PAN, strategy=Strategy.FULL_MASK),
                EntityRule(ENTITY_SSN, strategy=Strategy.FULL_MASK),
                EntityRule(ENTITY_IPV4, enabled=False),
            ),
        ),
        "support_log": RedactionPolicy(
            document_type="support_log",
            description="Pseudonymise people and hosts so incidents can still be correlated.",
            default_strategy=Strategy.HASH,
            rules=(
                EntityRule(ENTITY_CREDIT_CARD, strategy=Strategy.FULL_MASK),
                EntityRule(ENTITY_IPV4, strategy=Strategy.HASH),
            ),
        ),
        "contract": RedactionPolicy(
            document_type="contract",
            description="Tokenise parties and leave IPv4 references (network diagrams) readable.",
            rules=(
                EntityRule(ENTITY_IPV4, enabled=False),
                EntityRule(ENTITY_PHONE, min_confidence=0.8),
            ),
        ),
    }


class PolicyRegistry:
    """Holds the policies known to the service and resolves document types.

    Unknown document types fall back to the default policy.
    """

    def __init__(
        self,
        policies: Iterable[RedactionPolicy] = (),
        default: RedactionPolicy | None = None,
    ) -> None:
        self._policies: dict[str, RedactionPolicy] = {}
        self._default = default or _built_in_policies()[DEFAULT_POLICY_NAME]
        for policy in policies:
            self.register(policy)

    @classmethod
    def with_built_ins(cls) -> PolicyRegistry:
        """Create a registry populated with the built-in policies."""
        return cls(_built_in_policies().values())

    @property
    def default(self) -> RedactionPolicy:
        """Policy used for unknown document types."""
        return self._default

    def register(self, policy: RedactionPolicy, *, replace: bool = False) -> None:
        """Add a policy.

        Raises:
            PolicyError: If the document type is already registered and
                ``replace`` is False.
        """
        if policy.document_type in self._policies and not replace:
            raise PolicyError(f"policy for {policy.document_type!r} already registered")
        self._policies[policy.document_type] = policy

    def register_from_dict(self, data: Mapping[str, Any], *, replace: bool = False) -> RedactionPolicy:
        """Validate a dictionary, register it and return the resulting policy."""
        policy = RedactionPolicy.from_dict(data)
        self.register(policy, replace=replace)
        return policy

    def get(self, document_type: str | None) -> RedactionPolicy:
        """Return the policy for ``document_type``, or the default policy."""
        if document_type and document_type in self._policies:
            return self._policies[document_type]
        return self._default

    def document_types(self) -> list[str]:
        """Sorted list of explicitly registered document types."""
        return sorted(self._policies)
