"""Offline validation of extracted documents.

* :mod:`.rules` holds field validators (Luhn, IBAN mod-97, PAN, GSTIN, email,
  phone, PIN code, IFSC).
* :mod:`.cross_field` checks relationships between fields (totals, dates,
  currencies, percentages).
* :mod:`.engine` runs a :class:`RuleSet` and produces a :class:`ValidationReport`.
"""
from __future__ import annotations

from .cross_field import (
    CROSS_FIELD_RULES,
    check_currency_consistency,
    check_due_date,
    check_invoice_total,
    check_percentages,
)
from .engine import (
    FieldRule,
    RuleSet,
    ValidationEngine,
    ValidationReport,
    id_document_ruleset,
    invoice_ruleset,
    validate_document,
)
from .rules import (
    PhoneFormatError,
    Severity,
    ValidationIssue,
    check_email,
    check_gstin,
    check_iban,
    check_ifsc,
    check_luhn,
    check_pan,
    check_phone,
    check_pin_code,
    gstin_check_character,
    is_email_valid,
    is_gstin_valid,
    is_iban_valid,
    is_ifsc_valid,
    is_luhn_valid,
    is_pan_valid,
    is_phone_valid,
    is_pin_code_valid,
    to_e164,
)

__all__ = [
    "CROSS_FIELD_RULES",
    "FieldRule",
    "PhoneFormatError",
    "RuleSet",
    "Severity",
    "ValidationEngine",
    "ValidationIssue",
    "ValidationReport",
    "check_currency_consistency",
    "check_due_date",
    "check_email",
    "check_gstin",
    "check_iban",
    "check_ifsc",
    "check_invoice_total",
    "check_luhn",
    "check_pan",
    "check_percentages",
    "check_phone",
    "check_pin_code",
    "gstin_check_character",
    "id_document_ruleset",
    "invoice_ruleset",
    "is_email_valid",
    "is_gstin_valid",
    "is_iban_valid",
    "is_ifsc_valid",
    "is_luhn_valid",
    "is_pan_valid",
    "is_phone_valid",
    "is_pin_code_valid",
    "to_e164",
    "validate_document",
]
