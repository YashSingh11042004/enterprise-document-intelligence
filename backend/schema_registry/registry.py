"""Canonical document schemas: field specifications and a registry to look them up.

A :class:`DocumentSchema` lists :class:`FieldSpec` entries. Each field has a
canonical name, a :class:`FieldType`, a ``required`` flag, alternative spellings
(``aliases``), optional enum ``choices``, and an optional ``normalizer`` callable
that the mapper applies to raw values.

Alias matching ignores case and punctuation, so ``"Invoice No."``,
``"invoice_no"`` and ``"INVOICENO"`` all refer to the same key.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)

_IDENTIFIER_RE = re.compile(r"[a-z][a-z0-9_]*")
_NON_ALNUM_RE = re.compile(r"[^0-9a-z]+")

Normalizer = Callable[[Any], Any]


class FieldType(str, Enum):
    """The value kinds a schema field can hold."""

    STRING = "string"
    DATE = "date"
    MONEY = "money"
    NUMBER = "number"
    EMAIL = "email"
    PHONE = "phone"
    ENUM = "enum"
    PERCENT = "percent"


class DuplicateSchemaError(ValueError):
    """Raised when a schema name is registered twice without ``replace=True``."""


class SchemaDefinitionError(ValueError):
    """Raised when a schema or field definition is internally inconsistent."""


def normalize_key(key: str) -> str:
    """Canonical form of a key for matching: lower-case letters and digits only."""
    return _NON_ALNUM_RE.sub("", key.lower())


@dataclass(frozen=True)
class FieldSpec:
    """Specification of one field in a document schema.

    Args:
        name: Canonical snake_case field name.
        type: The value kind. Strings are converted to :class:`FieldType`.
        required: Whether a value must be present for the document to be complete.
        aliases: Other spellings of the key that should map to this field.
        choices: Allowed values for :attr:`FieldType.ENUM` fields.
        normalizer: Optional callable applied to raw values. It replaces the type's
            default normalization and may raise ``ValueError`` or ``TypeError``.
        description: Free-text description for documentation.
    """

    name: str
    type: FieldType
    required: bool = False
    aliases: tuple[str, ...] = ()
    choices: tuple[str, ...] = ()
    normalizer: Normalizer | None = None
    description: str = ""

    def __post_init__(self) -> None:
        if not _IDENTIFIER_RE.fullmatch(self.name):
            raise SchemaDefinitionError(f"invalid field name: {self.name!r}")
        try:
            field_type = FieldType(self.type)
        except ValueError as exc:
            raise SchemaDefinitionError(f"unknown field type: {self.type!r}") from exc
        object.__setattr__(self, "type", field_type)

        aliases = tuple(self.aliases)
        for alias in aliases:
            if not isinstance(alias, str) or not normalize_key(alias):
                raise SchemaDefinitionError(f"alias {alias!r} of {self.name} has no usable characters")
        if len({normalize_key(a) for a in aliases}) != len(aliases):
            raise SchemaDefinitionError(f"duplicate aliases on field {self.name}")
        object.__setattr__(self, "aliases", aliases)

        choices = tuple(self.choices)
        if field_type is FieldType.ENUM and not choices:
            raise SchemaDefinitionError(f"enum field {self.name} needs choices")
        if field_type is not FieldType.ENUM and choices:
            raise SchemaDefinitionError(f"only enum fields may define choices ({self.name})")
        if len({choice.lower() for choice in choices}) != len(choices):
            raise SchemaDefinitionError(f"enum choices of {self.name} must be unique")
        object.__setattr__(self, "choices", choices)

        if self.normalizer is not None and not callable(self.normalizer):
            raise SchemaDefinitionError(f"normalizer of {self.name} must be callable")

    @property
    def match_keys(self) -> frozenset[str]:
        """Normalized keys that identify this field: its name plus its aliases."""
        keys = {normalize_key(self.name)}
        keys.update(normalize_key(alias) for alias in self.aliases)
        return frozenset(key for key in keys if key)


@dataclass(frozen=True)
class DocumentSchema:
    """A named set of fields describing one kind of document."""

    name: str
    fields: tuple[FieldSpec, ...]
    description: str = ""
    _by_name: dict[str, FieldSpec] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not _IDENTIFIER_RE.fullmatch(self.name):
            raise SchemaDefinitionError(f"invalid schema name: {self.name!r}")
        fields = tuple(self.fields)
        if not fields:
            raise SchemaDefinitionError(f"schema {self.name} has no fields")
        by_name: dict[str, FieldSpec] = {}
        owners: dict[str, str] = {}
        for spec in fields:
            if not isinstance(spec, FieldSpec):
                raise SchemaDefinitionError(f"schema {self.name} contains a non-FieldSpec entry")
            if spec.name in by_name:
                raise SchemaDefinitionError(f"duplicate field {spec.name} in schema {self.name}")
            by_name[spec.name] = spec
            for key in spec.match_keys:
                if key in owners and owners[key] != spec.name:
                    raise SchemaDefinitionError(
                        f"key {key!r} is claimed by both {owners[key]} and {spec.name}"
                    )
                owners[key] = spec.name
        object.__setattr__(self, "fields", fields)
        object.__setattr__(self, "_by_name", by_name)

    def __contains__(self, name: object) -> bool:
        return name in self._by_name

    def __iter__(self) -> Iterator[FieldSpec]:
        return iter(self.fields)

    def get_field(self, name: str) -> FieldSpec:
        """Return the spec for ``name``.

        Raises:
            KeyError: If the schema has no such field.
        """
        try:
            return self._by_name[name]
        except KeyError as exc:
            raise KeyError(f"schema {self.name} has no field {name!r}") from exc

    @property
    def field_names(self) -> tuple[str, ...]:
        """Canonical field names in declaration order."""
        return tuple(spec.name for spec in self.fields)

    @property
    def required_fields(self) -> tuple[FieldSpec, ...]:
        """Fields marked ``required``, in declaration order."""
        return tuple(spec for spec in self.fields if spec.required)

    def key_index(self) -> dict[str, str]:
        """Map every normalized match key to its canonical field name."""
        index: dict[str, str] = {}
        for spec in self.fields:
            for key in spec.match_keys:
                index[key] = spec.name
        return index


class SchemaRegistry:
    """Holds schemas by name."""

    def __init__(self, schemas: Iterable[DocumentSchema] = ()) -> None:
        self._schemas: dict[str, DocumentSchema] = {}
        for schema in schemas:
            self.register(schema)

    def register(self, schema: DocumentSchema, *, replace: bool = False) -> DocumentSchema:
        """Add a schema. Returns it so the call can be chained.

        Raises:
            TypeError: If ``schema`` is not a :class:`DocumentSchema`.
            DuplicateSchemaError: If the name exists and ``replace`` is false.
        """
        if not isinstance(schema, DocumentSchema):
            raise TypeError(f"expected DocumentSchema, got {type(schema).__name__}")
        if schema.name in self._schemas and not replace:
            raise DuplicateSchemaError(f"schema {schema.name!r} is already registered")
        self._schemas[schema.name] = schema
        logger.debug("registered schema %s with %d fields", schema.name, len(schema.fields))
        return schema

    def get(self, name: str) -> DocumentSchema:
        """Return the schema called ``name``.

        Raises:
            KeyError: If no schema has that name. The message lists known names.
        """
        try:
            return self._schemas[name]
        except KeyError as exc:
            known = ", ".join(self.names()) or "none"
            raise KeyError(f"unknown schema {name!r}; registered: {known}") from exc

    def unregister(self, name: str) -> None:
        """Remove a schema.

        Raises:
            KeyError: If the schema is not registered.
        """
        if name not in self._schemas:
            raise KeyError(f"unknown schema {name!r}")
        del self._schemas[name]

    def names(self) -> tuple[str, ...]:
        """Registered schema names, sorted."""
        return tuple(sorted(self._schemas))

    def __contains__(self, name: object) -> bool:
        return name in self._schemas

    def __len__(self) -> int:
        return len(self._schemas)

    def __iter__(self) -> Iterator[DocumentSchema]:
        for name in self.names():
            yield self._schemas[name]


__all__ = [
    "DocumentSchema",
    "DuplicateSchemaError",
    "FieldSpec",
    "FieldType",
    "Normalizer",
    "SchemaDefinitionError",
    "SchemaRegistry",
    "normalize_key",
]
