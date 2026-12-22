"""Canonical document schemas, a registry of them, and a mapper for extracted key-value pairs.

* :mod:`.registry` defines :class:`FieldSpec`, :class:`DocumentSchema` and
  :class:`SchemaRegistry`.
* :mod:`.builtin` provides schemas for the document types the classifier knows.
* :mod:`.mapper` maps raw keys (exact, alias or fuzzy) onto a schema and
  normalizes values.
"""
from __future__ import annotations

from .builtin import (
    BUILTIN_SCHEMA_FACTORIES,
    build_builtin_registry,
    normalize_currency,
)
from .mapper import (
    DEFAULT_FUZZY_CUTOFF,
    FieldMatch,
    MappingResult,
    SchemaMapper,
    enum_normalizer,
)
from .registry import (
    DocumentSchema,
    DuplicateSchemaError,
    FieldSpec,
    FieldType,
    SchemaDefinitionError,
    SchemaRegistry,
    normalize_key,
)

__all__ = [
    "BUILTIN_SCHEMA_FACTORIES",
    "DEFAULT_FUZZY_CUTOFF",
    "DocumentSchema",
    "DuplicateSchemaError",
    "FieldMatch",
    "FieldSpec",
    "FieldType",
    "MappingResult",
    "SchemaDefinitionError",
    "SchemaMapper",
    "SchemaRegistry",
    "build_builtin_registry",
    "enum_normalizer",
    "normalize_currency",
    "normalize_key",
]
