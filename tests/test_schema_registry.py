"""Tests for backend.schema_registry: field specs, schemas, the registry, builtins and the mapper."""
from __future__ import annotations

import datetime as dt
import os
import sys
from decimal import Decimal

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from backend.classification.seed_corpus import SEED_CORPUS  # noqa: E402
from backend.normalization.dates import AmbiguityPolicy  # noqa: E402
from backend.normalization.money import Money  # noqa: E402
from backend.schema_registry.builtin import (  # noqa: E402
    CURRENCY_CHOICES,
    build_builtin_registry,
    normalize_currency,
)
from backend.schema_registry.mapper import (  # noqa: E402
    MATCH_EXACT,
    MATCH_FUZZY,
    MappingResult,
    SchemaMapper,
    enum_normalizer,
)
from backend.schema_registry.registry import (  # noqa: E402
    DocumentSchema,
    DuplicateSchemaError,
    FieldSpec,
    FieldType,
    SchemaDefinitionError,
    SchemaRegistry,
    normalize_key,
)
from backend.validation.engine import id_document_ruleset, invoice_ruleset  # noqa: E402


def _schema(*fields: FieldSpec, name: str = "sample") -> DocumentSchema:
    return DocumentSchema(name=name, fields=tuple(fields))


# ---------------------------------------------------------------------------
# FieldSpec and DocumentSchema
# ---------------------------------------------------------------------------

def test_normalize_key_ignores_case_and_punctuation() -> None:
    assert normalize_key("Invoice No.") == "invoiceno"
    assert normalize_key("invoice_no") == "invoiceno"
    assert normalize_key("INVOICE-NO") == "invoiceno"
    assert normalize_key("***") == ""


def test_field_spec_converts_string_type_and_exposes_match_keys() -> None:
    spec = FieldSpec("invoice_number", "string", aliases=("Invoice No", "bill_no"))  # type: ignore[arg-type]
    assert spec.type is FieldType.STRING
    assert spec.match_keys == frozenset({"invoicenumber", "invoiceno", "billno"})


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": "Bad Name", "type": FieldType.STRING},
        {"name": "ok", "type": "colour"},
        {"name": "ok", "type": FieldType.ENUM},
        {"name": "ok", "type": FieldType.STRING, "choices": ("a", "b")},
        {"name": "ok", "type": FieldType.STRING, "aliases": ("Invoice No", "invoice_no")},
        {"name": "ok", "type": FieldType.STRING, "aliases": ("***",)},
        {"name": "ok", "type": FieldType.ENUM, "choices": ("a", "A")},
        {"name": "ok", "type": FieldType.STRING, "normalizer": "not callable"},
    ],
)
def test_field_spec_rejects_inconsistent_definitions(kwargs: dict) -> None:
    with pytest.raises(SchemaDefinitionError):
        FieldSpec(**kwargs)


def test_document_schema_rejects_duplicate_fields_and_shared_keys() -> None:
    with pytest.raises(SchemaDefinitionError, match="duplicate field"):
        _schema(FieldSpec("a", FieldType.STRING), FieldSpec("a", FieldType.NUMBER))
    with pytest.raises(SchemaDefinitionError, match="claimed by both"):
        _schema(
            FieldSpec("a", FieldType.STRING, aliases=("shared",)),
            FieldSpec("b", FieldType.STRING, aliases=("Shared!",)),
        )
    with pytest.raises(SchemaDefinitionError, match="claimed by both"):
        _schema(FieldSpec("total", FieldType.MONEY), FieldSpec("grand", FieldType.MONEY, aliases=("Total",)))


def test_document_schema_requires_fields_and_valid_name() -> None:
    with pytest.raises(SchemaDefinitionError):
        DocumentSchema(name="empty", fields=())
    with pytest.raises(SchemaDefinitionError):
        DocumentSchema(name="Not Valid", fields=(FieldSpec("a", FieldType.STRING),))
    with pytest.raises(SchemaDefinitionError):
        DocumentSchema(name="x", fields=("not a spec",))  # type: ignore[arg-type]


def test_document_schema_accessors() -> None:
    schema = _schema(
        FieldSpec("number", FieldType.STRING, required=True),
        FieldSpec("total", FieldType.MONEY, required=True, aliases=("amount",)),
        FieldSpec("note", FieldType.STRING),
    )
    assert schema.field_names == ("number", "total", "note")
    assert [spec.name for spec in schema.required_fields] == ["number", "total"]
    assert "note" in schema and "missing" not in schema
    assert schema.get_field("total").aliases == ("amount",)
    assert schema.key_index()["amount"] == "total"
    assert [spec.name for spec in schema] == ["number", "total", "note"]
    with pytest.raises(KeyError, match="no field"):
        schema.get_field("missing")


def test_enum_fields_need_unique_choices() -> None:
    spec = FieldSpec("status", FieldType.ENUM, choices=("open", "closed"))
    assert spec.choices == ("open", "closed")


# ---------------------------------------------------------------------------
# SchemaRegistry
# ---------------------------------------------------------------------------

def test_registry_register_get_and_listing() -> None:
    registry = SchemaRegistry()
    schema = registry.register(_schema(FieldSpec("a", FieldType.STRING), name="alpha"))
    assert registry.get("alpha") is schema
    assert "alpha" in registry and len(registry) == 1
    assert registry.names() == ("alpha",)
    assert [item.name for item in registry] == ["alpha"]


def test_registry_duplicate_and_replace_semantics() -> None:
    registry = SchemaRegistry([_schema(FieldSpec("a", FieldType.STRING), name="alpha")])
    with pytest.raises(DuplicateSchemaError):
        registry.register(_schema(FieldSpec("b", FieldType.STRING), name="alpha"))
    replacement = _schema(FieldSpec("b", FieldType.STRING), name="alpha")
    registry.register(replacement, replace=True)
    assert registry.get("alpha") is replacement


def test_registry_unknown_names_produce_helpful_errors() -> None:
    registry = SchemaRegistry([_schema(FieldSpec("a", FieldType.STRING), name="alpha")])
    with pytest.raises(KeyError, match="registered: alpha"):
        registry.get("beta")
    with pytest.raises(KeyError):
        registry.unregister("beta")
    assert SchemaRegistry().names() == ()
    with pytest.raises(KeyError, match="registered: none"):
        SchemaRegistry().get("anything")


def test_registry_unregister_and_type_checks() -> None:
    registry = SchemaRegistry([_schema(FieldSpec("a", FieldType.STRING), name="alpha")])
    registry.unregister("alpha")
    assert "alpha" not in registry
    with pytest.raises(TypeError):
        registry.register({"name": "alpha"})  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# builtin schemas
# ---------------------------------------------------------------------------

EXPECTED_SCHEMAS = {
    "invoice",
    "receipt",
    "contract",
    "bank_statement",
    "resume",
    "purchase_order",
    "id_document",
    "report",
}


def test_builtin_registry_contains_every_document_type() -> None:
    registry = build_builtin_registry()
    assert set(registry.names()) == EXPECTED_SCHEMAS
    assert set(registry.names()) == set(SEED_CORPUS)


def test_every_builtin_schema_has_required_fields_and_valid_enums() -> None:
    for schema in build_builtin_registry():
        assert schema.required_fields, schema.name
        for spec in schema.fields:
            if spec.type is FieldType.ENUM:
                assert spec.choices, (schema.name, spec.name)


def test_validation_rulesets_only_reference_known_schema_fields() -> None:
    registry = build_builtin_registry()
    invoice_fields = set(registry.get("invoice").field_names)
    for rule in invoice_ruleset().field_rules:
        assert rule.field in invoice_fields, rule.field
    id_fields = set(registry.get("id_document").field_names)
    for rule in id_document_ruleset().field_rules:
        assert rule.field in id_fields, rule.field


def test_normalize_currency_maps_symbols_and_rejects_unlisted_codes() -> None:
    assert normalize_currency("Rs.") == "INR"
    assert normalize_currency("$") == "USD"
    assert "JPY" in CURRENCY_CHOICES
    assert "BHD" not in CURRENCY_CHOICES
    with pytest.raises(ValueError):
        normalize_currency("BHD")
    with pytest.raises(ValueError):
        normalize_currency(5)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# enum normalizer
# ---------------------------------------------------------------------------

def test_enum_normalizer_matches_case_and_separators() -> None:
    normalize = enum_normalizer(("savings", "fixed_deposit"))
    assert normalize("Fixed Deposit") == "fixed_deposit"
    assert normalize(" SAVINGS ") == "savings"
    assert normalize("fixed-deposit") == "fixed_deposit"
    with pytest.raises(ValueError, match="not one of"):
        normalize("crypto")
    with pytest.raises(ValueError):
        normalize(3)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# mapper: matching
# ---------------------------------------------------------------------------

INVOICE_RAW = {
    "Invoice No.": "INV-1",
    "Dated": "05/03/2024",
    "Seller": "  Acme   Corp ",
    "Grand Total": "1,23,456.00",
    "Currency": "Rs.",
    "gstn": "27AAPFU0939F1ZV",
    "Mobile": "98765 43210",
    "Email": "A@B.COM",
    "Random": "x",
    "blank": "",
    "Tax": None,
}


@pytest.fixture(scope="module")
def registry() -> SchemaRegistry:
    return build_builtin_registry()


def test_exact_and_alias_matches_are_normalized(registry: SchemaRegistry) -> None:
    mapper = SchemaMapper(
        registry.get("invoice"), date_policy=AmbiguityPolicy.DAYFIRST, default_currency="INR"
    )
    result = mapper.map(INVOICE_RAW)
    assert result.values["invoice_number"] == "INV-1"
    assert result.values["issue_date"] == dt.date(2024, 3, 5)
    assert result.values["vendor_name"] == "Acme Corp"
    assert result.values["total_amount"] == Money(Decimal("123456.00"), "INR")
    assert result.values["currency"] == "INR"
    assert result.values["vendor_phone"] == "+919876543210"
    assert result.values["vendor_email"] == "a@b.com"
    assert result.values["vendor_gstin"] == "27AAPFU0939F1ZV"


def test_money_values_use_default_currency_when_symbol_missing(registry: SchemaRegistry) -> None:
    mapper = SchemaMapper(registry.get("invoice"), default_currency="INR")
    result = mapper.map({"invoice_number": "1", "issue_date": "2024-01-02", "vendor_name": "A", "total": "1,000"})
    assert result.values["total_amount"] == Money(Decimal("1000"), "INR")
    assert result.is_complete is True


def test_money_without_currency_and_no_default_is_a_conversion_error(registry: SchemaRegistry) -> None:
    mapper = SchemaMapper(registry.get("invoice"))
    result = mapper.map({"invoice_number": "1", "issue_date": "2024-01-02", "vendor_name": "A", "total": "1000"})
    assert "total_amount" in result.conversion_errors
    assert result.values["total_amount"] == "1000"
    assert result.is_complete is False


def test_fuzzy_match_recovers_typos_with_similarity_score(registry: SchemaRegistry) -> None:
    mapper = SchemaMapper(registry.get("invoice"))
    result = mapper.map({"Invoice Numbr": "INV-7"})
    match = result.matches["invoice_number"]
    assert match.method == MATCH_FUZZY
    assert 0.8 <= match.score < 1.0
    assert match.source_key == "Invoice Numbr"


def test_exact_matches_outrank_fuzzy_matches(registry: SchemaRegistry) -> None:
    mapper = SchemaMapper(registry.get("invoice"))
    result = mapper.map({"Invoice Numbr": "FUZZY", "invoice_no": "EXACT"})
    assert result.values["invoice_number"] == "EXACT"
    assert result.matches["invoice_number"].method == MATCH_EXACT
    assert "Invoice Numbr" in result.unmapped_keys


def test_fuzzy_cutoff_can_disable_fuzzy_matching(registry: SchemaRegistry) -> None:
    strict = SchemaMapper(registry.get("invoice"), fuzzy_cutoff=1.0)
    result = strict.map({"Invoice Numbr": "INV-7"})
    assert "invoice_number" not in result.values
    assert result.unmapped_keys == ("Invoice Numbr",)


def test_duplicate_targets_keep_first_key_and_report_the_other(registry: SchemaRegistry) -> None:
    mapper = SchemaMapper(registry.get("invoice"))
    result = mapper.map({"Invoice No": "FIRST", "invoice_number": "SECOND"})
    assert result.values["invoice_number"] == "FIRST"
    assert result.unmapped_keys == ("invoice_number",)


def test_blank_values_never_claim_a_field(registry: SchemaRegistry) -> None:
    mapper = SchemaMapper(registry.get("invoice"))
    result = mapper.map({"invoice_number": "", "Invoice No": "A", "notes": "   "})
    assert result.values["invoice_number"] == "A"
    assert result.unmapped_keys == ()


def test_unmapped_keys_are_reported_in_input_order(registry: SchemaRegistry) -> None:
    mapper = SchemaMapper(registry.get("invoice"))
    result = mapper.map({"zebra": "1", "invoice_number": "X", "apple": "2", "***": "3"})
    assert result.unmapped_keys == ("zebra", "apple", "***")


def test_non_string_keys_are_unmapped(registry: SchemaRegistry) -> None:
    result = SchemaMapper(registry.get("invoice")).map({5: "value", "invoice_number": "X"})
    assert "5" in result.unmapped_keys


def test_mapper_requires_mapping_input_and_valid_configuration(registry: SchemaRegistry) -> None:
    mapper = SchemaMapper(registry.get("invoice"))
    with pytest.raises(TypeError):
        mapper.map(["invoice_number"])  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        SchemaMapper(registry.get("invoice"), fuzzy_cutoff=0.0)
    with pytest.raises(TypeError):
        SchemaMapper({"name": "invoice"})  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# mapper: required fields, conversion errors and completeness
# ---------------------------------------------------------------------------

def test_missing_required_fields_are_listed(registry: SchemaRegistry) -> None:
    result = SchemaMapper(registry.get("invoice")).map({"vendor": "Only a vendor"})
    assert result.missing_required == ("invoice_number", "issue_date", "total_amount")
    assert result.is_complete is False
    assert result.values == {"vendor_name": "Only a vendor"}


def test_complete_record_has_no_missing_fields(registry: SchemaRegistry) -> None:
    result = SchemaMapper(registry.get("receipt"), default_currency="INR").map(
        {"merchant": "Cafe", "date": "2024-05-01", "total": "250.00 INR"}
    )
    assert result.missing_required == ()
    assert result.is_complete is True
    assert isinstance(result, MappingResult)


def test_ambiguous_date_is_a_conversion_error_that_keeps_the_raw_value(registry: SchemaRegistry) -> None:
    result = SchemaMapper(registry.get("invoice")).map({"Dated": "05/03/2024", "invoice_number": "1"})
    assert "issue_date" in result.conversion_errors
    assert result.values["issue_date"] == "05/03/2024"
    assert "issue_date" not in result.missing_required


def test_bad_email_and_phone_are_conversion_errors(registry: SchemaRegistry) -> None:
    result = SchemaMapper(registry.get("resume")).map({"Email": "not-an-email", "Phone": "12345", "Name": "Ana"})
    assert set(result.conversion_errors) == {"email", "phone"}
    assert result.values["candidate_name"] == "Ana"


def test_numeric_and_percent_like_values_are_parsed(registry: SchemaRegistry) -> None:
    result = SchemaMapper(registry.get("resume")).map({"years of experience": "1,250", "name": "Ana"})
    assert result.values["total_experience_years"] == Decimal("1250")


def test_enum_values_are_canonicalized(registry: SchemaRegistry) -> None:
    mapper = SchemaMapper(registry.get("bank_statement"))
    result = mapper.map({"Account Type": "Fixed deposit", "Holder": "R Mehta"})
    assert result.values["account_type"] == "fixed_deposit"
    invalid = mapper.map({"Account Type": "Crypto wallet"})
    assert "account_type" in invalid.conversion_errors


def test_custom_normalizer_overrides_default(registry: SchemaRegistry) -> None:
    custom = FieldSpec("code", FieldType.STRING, required=True, normalizer=lambda value: str(value).upper())
    schema = DocumentSchema(name="coded", fields=(custom,))
    result = SchemaMapper(schema).map({"CODE": "abc"})
    assert result.values["code"] == "ABC"
    assert result.is_complete is True


def test_failing_custom_normalizer_is_recorded(registry: SchemaRegistry) -> None:
    def strict(value: object) -> int:
        if not isinstance(value, int):
            raise ValueError("needs an int")
        return value

    schema = DocumentSchema(name="numbers", fields=(FieldSpec("count", FieldType.STRING, normalizer=strict),))
    result = SchemaMapper(schema).map({"count": "seven"})
    assert result.conversion_errors == {"count": "needs an int"}
    assert result.values["count"] == "seven"


def test_date_policy_can_be_monthfirst(registry: SchemaRegistry) -> None:
    mapper = SchemaMapper(registry.get("invoice"), date_policy="monthfirst")
    result = mapper.map({"Dated": "05/03/2024", "invoice_number": "1"})
    assert result.values["issue_date"] == dt.date(2024, 5, 3)


def test_two_digit_pivot_is_passed_to_date_normalizer(registry: SchemaRegistry) -> None:
    mapper = SchemaMapper(registry.get("invoice"), date_policy="dayfirst", two_digit_pivot=20)
    result = mapper.map({"Dated": "05-03-24", "invoice_number": "1"})
    assert result.values["issue_date"] == dt.date(1924, 3, 5)


def test_bank_statement_end_to_end(registry: SchemaRegistry) -> None:
    raw = {
        "Customer Name": "Priya Raman",
        "Acct No": "00123456",
        "From": "01 Mar 2024",
        "To": "31 Mar 2024",
        "Opening": "52,310.45",
        "Closing": "48,902.10",
        "Currency": "INR",
    }
    result = SchemaMapper(registry.get("bank_statement"), default_currency="INR").map(raw)
    assert result.is_complete is True
    assert result.values["statement_end"] == dt.date(2024, 3, 31)
    assert result.values["opening_balance"] == Money(Decimal("52310.45"), "INR")
    assert result.matches["account_holder"].method == MATCH_EXACT
    assert result.matches["account_holder"].score == 1.0
