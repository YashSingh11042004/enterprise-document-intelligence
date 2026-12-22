"""Tests for backend.validation: field validators, cross-field rules and the rule engine."""
from __future__ import annotations

import os
import sys
from decimal import Decimal

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from backend.normalization.money import Money  # noqa: E402
from backend.validation.cross_field import (  # noqa: E402
    check_currency_consistency,
    check_due_date,
    check_invoice_total,
    check_percentages,
)
from backend.validation.engine import (  # noqa: E402
    FieldRule,
    RuleSet,
    ValidationEngine,
    id_document_ruleset,
    invoice_ruleset,
    validate_document,
)
from backend.validation.rules import (  # noqa: E402
    PhoneFormatError,
    Severity,
    ValidationIssue,
    check_email,
    check_gstin,
    check_gstin_or_pan,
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


# ---------------------------------------------------------------------------
# Luhn
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("number", ["4111 1111 1111 1111", "4242-4242-4242-4242", "4111111111111111", "79927398713"])
def test_luhn_accepts_valid_numbers(number: str) -> None:
    assert is_luhn_valid(number) is True


@pytest.mark.parametrize("number", ["1234567812345678", "4111111111111112", "", "7", "12a4", "-"])
def test_luhn_rejects_invalid_numbers(number: str) -> None:
    assert is_luhn_valid(number) is False


def test_check_luhn_returns_issue_or_none() -> None:
    assert check_luhn("4111111111111111") is None
    issue = check_luhn("1234", "card")
    assert issue is not None
    assert issue.code == "invalid_luhn"
    assert issue.field == "card"
    assert issue.severity is Severity.ERROR


def test_check_luhn_accepts_integers_and_skips_blanks() -> None:
    assert check_luhn(4111111111111111) is None
    assert check_luhn(None) is None
    assert check_luhn("   ") is None


def test_check_luhn_reports_wrong_types() -> None:
    issue = check_luhn(True)
    assert issue is not None and issue.code == "invalid_type"


# ---------------------------------------------------------------------------
# IBAN
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("iban", ["GB82 WEST 1234 5698 7654 32", "DE89370400440532013000", "gb82west12345698765432"])
def test_iban_accepts_valid_examples(iban: str) -> None:
    assert is_iban_valid(iban) is True


@pytest.mark.parametrize(
    "iban",
    [
        "DE89370400440532013001",
        "GB82WEST12345698765433",
        "DE8937040044053201300",
        "XX",
        "1234567890",
        "GB82 WEST 1234 5698 7654 3",
    ],
)
def test_iban_rejects_bad_checksum_length_or_format(iban: str) -> None:
    assert is_iban_valid(iban) is False


def test_check_iban_issue_code() -> None:
    assert check_iban("DE89370400440532013000") is None
    issue = check_iban("DE89370400440532013001")
    assert issue is not None and issue.code == "invalid_iban"


# ---------------------------------------------------------------------------
# PAN
# ---------------------------------------------------------------------------

def test_pan_structure_and_holder_type() -> None:
    assert is_pan_valid("ABCPE1234F") is True
    assert is_pan_valid("abcpe1234f") is True
    assert is_pan_valid("ABCXE1234F") is False
    assert is_pan_valid("ABCPE1234") is False
    assert is_pan_valid("ABCPE12345") is False


def test_check_pan_issue_and_blanks() -> None:
    assert check_pan("ABCPE1234F") is None
    assert check_pan("") is None
    issue = check_pan("ABCXE1234F")
    assert issue is not None and issue.code == "invalid_pan"


# ---------------------------------------------------------------------------
# GSTIN
# ---------------------------------------------------------------------------

def test_gstin_checksum_matches_known_sample() -> None:
    assert gstin_check_character("27AAPFU0939F1Z") == "V"
    assert is_gstin_valid("27AAPFU0939F1ZV") is True


def test_gstin_rejects_wrong_check_character_and_state() -> None:
    assert is_gstin_valid("27AAPFU0939F1ZW") is False
    assert is_gstin_valid("99AAPFU0939F1ZV") is False
    assert is_gstin_valid("27AAPFU0939F1Z") is False


def test_gstin_check_character_requires_fourteen_characters() -> None:
    with pytest.raises(ValueError):
        gstin_check_character("27AAPFU0939F1")


def test_check_gstin_issue() -> None:
    assert check_gstin("27AAPFU0939F1ZV") is None
    issue = check_gstin("29ABCDE1234F1Z5")
    assert issue is not None and issue.code == "invalid_gstin"


def test_gstin_or_pan_accepts_either() -> None:
    assert check_gstin_or_pan("27AAPFU0939F1ZV") is None
    assert check_gstin_or_pan("ABCPE1234F") is None
    issue = check_gstin_or_pan("neither")
    assert issue is not None and issue.code == "invalid_tax_id"


# ---------------------------------------------------------------------------
# Email
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("address", ["a.b@example.co.in", "user+tag@sub.domain.org", "x_y-z@host.io"])
def test_email_accepts_common_addresses(address: str) -> None:
    assert is_email_valid(address) is True


@pytest.mark.parametrize(
    "address",
    ["a..b@x.com", "@x.com", "a@x", "a@x.c", "a b@x.com", "a@-x.com", "a@b@x.com", "a" * 65 + "@x.com", ".a@x.com"],
)
def test_email_rejects_malformed_addresses(address: str) -> None:
    assert is_email_valid(address) is False


def test_check_email_issue() -> None:
    assert check_email("ok@example.com") is None
    issue = check_email("not-an-email")
    assert issue is not None and issue.code == "invalid_email"


# ---------------------------------------------------------------------------
# Phone numbers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("raw", "e164"),
    [
        ("98765 43210", "+919876543210"),
        ("+91 (98765) 43210", "+919876543210"),
        ("0091 98765 43210", "+919876543210"),
        ("09876543210", "+919876543210"),
        ("+91-98765-43210", "+919876543210"),
        ("919876543210", "+919876543210"),
        ("+44 20 7946 0958", "+442079460958"),
    ],
)
def test_to_e164_normalizes_indian_and_international(raw: str, e164: str) -> None:
    assert to_e164(raw) == e164


@pytest.mark.parametrize("raw", ["1234567890", "12345", "+0123456789", "abc", "", "98765 4321 0000 1", "+91 98765 4321a"])
def test_to_e164_rejects_malformed_numbers(raw: str) -> None:
    with pytest.raises(PhoneFormatError):
        to_e164(raw)


def test_to_e164_without_default_country_requires_plus() -> None:
    with pytest.raises(PhoneFormatError):
        to_e164("98765 43210", default_country=None)
    with pytest.raises(PhoneFormatError):
        to_e164("98765 43210", default_country="US")
    assert to_e164("+1 415 555 0100", default_country=None) == "+14155550100"


def test_phone_predicate_and_issue() -> None:
    assert is_phone_valid("98765 43210") is True
    assert is_phone_valid("12345") is False
    assert check_phone("98765 43210") is None
    issue = check_phone("12345", "mobile")
    assert issue is not None and issue.code == "invalid_phone" and issue.field == "mobile"


# ---------------------------------------------------------------------------
# PIN code and IFSC
# ---------------------------------------------------------------------------

def test_pin_code_rules() -> None:
    assert is_pin_code_valid("560001") is True
    assert is_pin_code_valid(" 110011 ") is True
    assert is_pin_code_valid("060001") is False
    assert is_pin_code_valid("56001") is False
    issue = check_pin_code("12", "postal_code")
    assert issue is not None and issue.code == "invalid_pin_code"


def test_ifsc_rules() -> None:
    assert is_ifsc_valid("HDFC0001234") is True
    assert is_ifsc_valid("hdfc0001234") is True
    assert is_ifsc_valid("HDFC1001234") is False
    assert is_ifsc_valid("HDFC000123") is False
    assert check_ifsc("HDFC0001234") is None
    issue = check_ifsc("HDFC1001234")
    assert issue is not None and issue.code == "invalid_ifsc"


def test_issue_dataclass_defaults() -> None:
    issue = ValidationIssue("f", "code", "message")
    assert issue.severity is Severity.ERROR
    with pytest.raises(AttributeError):
        issue.field = "other"  # type: ignore[misc]


# ---------------------------------------------------------------------------
# cross-field rules: invoice totals
# ---------------------------------------------------------------------------

def _invoice(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "line_items": [
            {"amount": "1,500.00", "currency": "INR", "tax_rate": "18%"},
            {"amount": "2,000.00", "currency": "INR", "tax_rate": "18%"},
        ],
        "subtotal": "3500.00",
        "tax_amount": "630.00",
        "total_amount": "4130.00",
        "currency": "INR",
    }
    base.update(overrides)
    return base


def test_invoice_total_passes_when_arithmetic_holds() -> None:
    assert check_invoice_total(_invoice()) == []


def test_invoice_total_detects_mismatch() -> None:
    issues = check_invoice_total(_invoice(total_amount="4000.00"))
    assert [issue.code for issue in issues] == ["total_mismatch"]


def test_invoice_total_within_tolerance_passes() -> None:
    assert check_invoice_total(_invoice(total_amount="4130.005")) == []
    issues = check_invoice_total(_invoice(total_amount="4130.50"), tolerance=Decimal("0.10"))
    assert issues and issues[0].code == "total_mismatch"


def test_invoice_total_uses_line_sum_when_subtotal_missing() -> None:
    doc = _invoice()
    del doc["subtotal"]
    assert check_invoice_total(doc) == []
    doc["total_amount"] = "3500.00"
    assert check_invoice_total(doc)[0].code == "total_mismatch"


def test_invoice_total_treats_missing_tax_as_zero() -> None:
    doc = _invoice(total_amount="3500.00")
    del doc["tax_amount"]
    assert check_invoice_total(doc) == []


def test_invoice_total_reports_subtotal_that_disagrees_with_lines() -> None:
    issues = check_invoice_total(_invoice(subtotal="3000.00", total_amount="3630.00", tax_amount="630.00"))
    codes = [issue.code for issue in issues]
    assert "subtotal_mismatch" in codes


def test_invoice_total_is_skipped_without_a_total() -> None:
    doc = _invoice()
    del doc["total_amount"]
    assert check_invoice_total(doc) == []


def test_invoice_total_warns_when_a_line_amount_is_missing() -> None:
    doc = _invoice()
    doc["line_items"] = [{"amount": "1,500.00"}, {"description": "no amount"}]
    issues = check_invoice_total(doc)
    assert [issue.code for issue in issues] == ["incomplete_line_items"]
    assert issues[0].severity is Severity.WARNING


def test_invoice_total_warns_on_unparseable_amounts() -> None:
    issues = check_invoice_total({"total_amount": "about four thousand"})
    assert issues[0].code == "unparseable_amount"
    assert issues[0].severity is Severity.WARNING


def test_invoice_total_accepts_money_objects_and_numbers() -> None:
    doc = {"subtotal": Money(Decimal("100"), "USD"), "tax_amount": 18, "total_amount": Decimal("118")}
    assert check_invoice_total(doc) == []


def test_invoice_total_flags_malformed_line_items_structure() -> None:
    issues = check_invoice_total({"total_amount": "10", "line_items": "not-a-list"})
    assert issues[0].code == "invalid_structure"
    issues = check_invoice_total({"total_amount": "10", "line_items": ["x"]})
    assert issues[0].code == "invalid_structure"


def test_invoice_total_rejects_negative_tolerance() -> None:
    with pytest.raises(ValueError):
        check_invoice_total(_invoice(), tolerance=Decimal("-1"))


# ---------------------------------------------------------------------------
# cross-field rules: dates, currencies and percentages
# ---------------------------------------------------------------------------

def test_due_date_must_not_precede_issue_date() -> None:
    assert check_due_date({"issue_date": "2024-03-01", "due_date": "2024-03-31"}) == []
    assert check_due_date({"issue_date": "2024-03-01", "due_date": "2024-03-01"}) == []
    issues = check_due_date({"issue_date": "2024-03-01", "due_date": "2024-02-28"})
    assert [issue.code for issue in issues] == ["due_before_issue"]


def test_due_date_unreadable_or_ambiguous_values_warn() -> None:
    issues = check_due_date({"issue_date": "05/03/2024", "due_date": "2024-04-01"})
    assert issues[0].code == "unreadable_date" and issues[0].severity is Severity.WARNING
    assert check_due_date({"issue_date": "05/03/2024", "due_date": "2024-04-01"}, ambiguous="dayfirst") == []
    issues = check_due_date({"issue_date": "soon", "due_date": "2024-04-01"})
    assert issues[0].code == "unreadable_date"


def test_due_date_skipped_when_either_side_is_missing() -> None:
    assert check_due_date({"issue_date": "2024-03-01"}) == []
    assert check_due_date({"due_date": "", "issue_date": "2024-03-01"}) == []


def test_currency_consistency_accepts_aliases_for_same_code() -> None:
    doc = {"currency": "Rs.", "line_items": [{"currency": "INR"}, {"currency": "rupees"}]}
    assert check_currency_consistency(doc) == []


def test_currency_consistency_detects_mixed_currencies() -> None:
    doc = {"currency": "USD", "line_items": [{"currency": "EUR"}]}
    issues = check_currency_consistency(doc)
    assert [issue.code for issue in issues] == ["mixed_currency"]


def test_currency_consistency_warns_on_unknown_currency() -> None:
    issues = check_currency_consistency({"currency": "zzz"})
    assert issues[0].code == "unknown_currency"
    assert issues[0].severity is Severity.WARNING


def test_percentages_must_lie_between_zero_and_one_hundred() -> None:
    assert check_percentages({"discount_percent": "5%", "line_items": [{"tax_rate": "18%"}]}) == []
    assert check_percentages({"tax_percentage": 0, "discount_pct": 100}) == []
    issues = check_percentages({"discount_percent": 150})
    assert [issue.code for issue in issues] == ["percent_out_of_range"]
    issues = check_percentages({"line_items": [{"tax_rate": "abc%"}]})
    assert issues[0].code == "invalid_percent" and issues[0].field == "line_items[0].tax_rate"
    assert check_percentages({"discount_percent": ""}) == []


def test_percentage_detects_negative_values_inside_lines() -> None:
    issues = check_percentages({"line_items": [{"discount_percent": "-1"}]})
    assert issues[0].code == "percent_out_of_range"


# ---------------------------------------------------------------------------
# engine and reports
# ---------------------------------------------------------------------------

def test_empty_ruleset_scores_full_and_passes() -> None:
    report = validate_document({}, RuleSet(name="empty"))
    assert report.passed is True
    assert report.score == 100.0
    assert report.checks == 0


def test_required_fields_are_enforced() -> None:
    ruleset = RuleSet(name="r", field_rules=(FieldRule("name", required=True),))
    report = validate_document({"name": "  "}, ruleset)
    assert report.passed is False
    assert [issue.code for issue in report.errors] == ["required"]
    assert report.score == 0.0


def test_optional_missing_field_is_not_a_check() -> None:
    ruleset = RuleSet(name="r", field_rules=(FieldRule("email", check_email),))
    report = validate_document({}, ruleset)
    assert report.checks == 0
    assert report.passed is True


def test_warnings_do_not_fail_a_document_but_lower_the_score() -> None:
    ruleset = RuleSet(
        name="r",
        field_rules=(
            FieldRule("a", required=True),
            FieldRule("ifsc", check_ifsc, severity=Severity.WARNING),
        ),
    )
    report = validate_document({"a": "x", "ifsc": "BAD"}, ruleset)
    assert report.passed is True
    assert len(report.warnings) == 1
    assert report.score == pytest.approx(75.0)
    assert report.issues == report.errors + report.warnings


def test_field_rule_severity_overrides_issue_severity() -> None:
    ruleset = RuleSet(name="r", field_rules=(FieldRule("pan", check_pan, severity=Severity.WARNING),))
    report = validate_document({"pan": "nope"}, ruleset)
    assert report.errors == ()
    assert report.warnings[0].severity is Severity.WARNING


def test_validator_exceptions_become_issues() -> None:
    def broken(value: object, field: str) -> ValidationIssue | None:
        raise ValueError("boom")

    ruleset = RuleSet(name="r", field_rules=(FieldRule("x", broken),))
    report = validate_document({"x": 1}, ruleset)
    assert report.errors[0].code == "validator_error"
    assert "boom" in report.errors[0].message


def test_cross_rule_exceptions_become_warnings() -> None:
    def explode(document: object) -> list[ValidationIssue]:
        raise TypeError("bad shape")

    ruleset = RuleSet(name="r", cross_rules=(("explode", explode),))
    report = validate_document({}, ruleset)
    assert report.passed is True
    assert report.warnings[0].code == "rule_error"


def test_ruleset_rejects_duplicates_and_blank_names() -> None:
    with pytest.raises(ValueError):
        RuleSet(name="r", field_rules=(FieldRule("a"), FieldRule("a")))
    with pytest.raises(ValueError):
        RuleSet(name=" ")
    with pytest.raises(ValueError):
        RuleSet(name="r", cross_rules=(("same", check_percentages), ("same", check_percentages)))
    with pytest.raises(ValueError):
        FieldRule("  ")
    with pytest.raises(TypeError):
        FieldRule("a", severity="error")  # type: ignore[arg-type]


def test_engine_rejects_wrong_arguments() -> None:
    with pytest.raises(TypeError):
        ValidationEngine({"name": "x"})  # type: ignore[arg-type]
    engine = ValidationEngine(RuleSet(name="r"))
    with pytest.raises(TypeError):
        engine.run(["not", "a", "mapping"])  # type: ignore[arg-type]


def test_full_invoice_passes_the_invoice_ruleset() -> None:
    document = {
        "invoice_number": "INV-2024-001",
        "issue_date": "2024-03-01",
        "due_date": "2024-03-31",
        "total_amount": "1,23,456.00",
        "subtotal": "1,23,456.00",
        "tax_amount": "0",
        "currency": "INR",
        "vendor_gstin": "27AAPFU0939F1ZV",
        "vendor_pan": "ABCPE1234F",
        "vendor_email": "billing@acme.in",
        "vendor_phone": "+91 98765 43210",
        "bank_iban": "DE89370400440532013000",
        "bank_ifsc": "HDFC0001234",
        "postal_code": "560001",
        "line_items": [{"amount": "1,23,456.00", "currency": "INR"}],
    }
    report = ValidationEngine(invoice_ruleset()).run(document)
    assert report.passed is True
    assert report.errors == ()
    assert report.warnings == ()
    assert report.score == 100.0


def test_invoice_ruleset_flags_bad_identifiers_and_arithmetic() -> None:
    document = {
        "invoice_number": "INV-9",
        "issue_date": "2024-03-01",
        "total_amount": "5000.00",
        "subtotal": "4000.00",
        "tax_amount": "0",
        "vendor_gstin": "29ABCDE1234F1Z5",
        "bank_ifsc": "HDFC1001234",
    }
    report = validate_document(document, invoice_ruleset())
    error_codes = {issue.code for issue in report.errors}
    warning_codes = {issue.code for issue in report.warnings}
    assert "invalid_gstin" in error_codes
    assert "total_mismatch" in error_codes
    assert "invalid_ifsc" in warning_codes
    assert report.passed is False
    assert 0.0 <= report.score < 100.0


def test_invoice_ruleset_requires_core_fields() -> None:
    report = validate_document({"vendor_name": "Acme"}, invoice_ruleset())
    required = {issue.field for issue in report.errors if issue.code == "required"}
    assert required == {"invoice_number", "issue_date", "total_amount"}


def test_id_document_ruleset_checks_pan_and_required_identity_fields() -> None:
    report = validate_document({"pan_number": "ABCXE1234F"}, id_document_ruleset())
    fields = {issue.field for issue in report.errors}
    assert {"document_number", "full_name", "date_of_birth", "pan_number"} <= fields
    ok = validate_document(
        {"document_number": "P1234567", "full_name": "A B", "date_of_birth": "1990-01-01", "pan_number": "ABCPE1234F"},
        id_document_ruleset(),
    )
    assert ok.passed is True


def test_ruleset_accessors() -> None:
    engine = ValidationEngine(invoice_ruleset())
    assert engine.ruleset.name == "invoice"
    assert any(rule.field == "vendor_gstin" for rule in engine.ruleset.field_rules)
