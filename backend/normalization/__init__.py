"""Offline normalization of extracted values: dates, money, numbers, text and units.

Every helper in this package is deterministic, needs no network access, and uses
the standard library only. Money is represented with :class:`decimal.Decimal`.
"""
from __future__ import annotations

from .dates import (
    AmbiguityPolicy,
    DateParseError,
    is_ambiguous_numeric,
    parse_date,
    try_parse_date,
)
from .money import (
    CurrencyMismatchError,
    Money,
    MoneyParseError,
    format_indian,
    format_money,
    format_western,
    parse_amount,
    parse_money,
    resolve_currency_code,
    sum_by_currency,
    total_money,
)
from .numbers import (
    int_to_roman,
    int_to_words,
    is_roman,
    ordinal_suffix,
    ordinal_to_int,
    roman_to_int,
    words_to_int,
)
from .text import (
    clean_address,
    collapse_whitespace,
    fold_accents,
    normalize_unicode,
    title_case_name,
)
from .units import (
    IncompatibleUnitsError,
    Quantity,
    UnitError,
    convert,
    parse_quantity,
    sum_quantities,
)

__all__ = [
    "AmbiguityPolicy",
    "CurrencyMismatchError",
    "DateParseError",
    "IncompatibleUnitsError",
    "Money",
    "MoneyParseError",
    "Quantity",
    "UnitError",
    "clean_address",
    "collapse_whitespace",
    "convert",
    "fold_accents",
    "format_indian",
    "format_money",
    "format_western",
    "int_to_roman",
    "int_to_words",
    "is_ambiguous_numeric",
    "is_roman",
    "normalize_unicode",
    "ordinal_suffix",
    "ordinal_to_int",
    "parse_amount",
    "parse_date",
    "parse_money",
    "parse_quantity",
    "resolve_currency_code",
    "roman_to_int",
    "sum_by_currency",
    "sum_quantities",
    "title_case_name",
    "total_money",
    "try_parse_date",
    "words_to_int",
]
