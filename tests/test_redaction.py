"""Tests for backend.redaction: detectors, policies, redaction strategies and audit output."""
from __future__ import annotations

import json

import pytest

from backend.redaction import (
    ENTITY_AADHAAR,
    ENTITY_CREDIT_CARD,
    ENTITY_EMAIL,
    ENTITY_IBAN,
    ENTITY_IPV4,
    ENTITY_PAN,
    ENTITY_PHONE,
    ENTITY_SSN,
    AuditEntry,
    DeniedTerm,
    EntityRule,
    PolicyError,
    PolicyRegistry,
    RedactionError,
    RedactionPolicy,
    Redactor,
    Span,
    Strategy,
    TokenVault,
    aadhaar_detector,
    card_brand,
    card_detector,
    default_detectors,
    detect_entities,
    email_detector,
    iban_checksum_valid,
    iban_detector,
    indian_phone_detector,
    ipv4_detector,
    is_valid_aadhaar,
    literal_detector,
    luhn_valid,
    mask_full,
    mask_keep_last,
    normalize_value,
    pan_detector,
    priority_for,
    redact_text,
    resolve_overlaps,
    ssn_detector,
    summarize_audit,
    verhoeff_check_digit,
    verhoeff_checksum_valid,
)


# ---------------------------------------------------------------------------
# Helpers that build checksum-valid identifiers at test time
# ---------------------------------------------------------------------------


def make_aadhaar(payload11: str) -> str:
    """Append the Verhoeff check digit to an 11-digit payload."""
    assert len(payload11) == 11
    return payload11 + str(verhoeff_check_digit(payload11))


def make_card(partial: str) -> str:
    """Append the Luhn check digit to a partial card number."""
    for digit in "0123456789":
        if luhn_valid(partial + digit):
            return partial + digit
    raise AssertionError("no Luhn digit found")


def make_iban(country: str, bban: str) -> str:
    """Compute the ISO 13616 check digits for a country code and BBAN."""
    numeric = "".join(str(int(ch, 36)) for ch in bban + country + "00")
    check = 98 - int(numeric) % 97
    return f"{country}{check:02d}{bban}"


def values_of(spans: list[Span]) -> list[str]:
    return [span.value for span in spans]


# ---------------------------------------------------------------------------
# Checksum validators
# ---------------------------------------------------------------------------


def test_verhoeff_known_answer_and_single_digit_errors_are_caught():
    assert verhoeff_check_digit("236") == 3
    assert verhoeff_checksum_valid("2363")
    assert not verhoeff_checksum_valid("2364")
    base = "23456789012"
    valid = make_aadhaar(base)
    for position in range(len(valid)):
        for replacement in "0123456789":
            if replacement == valid[position]:
                continue
            tampered = valid[:position] + replacement + valid[position + 1 :]
            assert not verhoeff_checksum_valid(tampered)


def test_verhoeff_rejects_non_digit_input():
    assert not verhoeff_checksum_valid("")
    assert not verhoeff_checksum_valid("12a4")
    with pytest.raises(ValueError):
        verhoeff_check_digit("12-4")


@pytest.mark.parametrize(
    ("number", "expected"),
    [
        (make_aadhaar("23456789012"), True),
        (make_aadhaar("98765432101"), True),
        ("123456789012", False),  # starts with 1, never issued
        ("234567890120", False),  # wrong check digit
        ("2345678901", False),  # too short
    ],
)
def test_aadhaar_validation(number: str, expected: bool):
    assert is_valid_aadhaar(number) is expected


def test_aadhaar_detector_finds_valid_and_rejects_invalid_numbers():
    valid = make_aadhaar("23456789012")
    spaced = f"{valid[:4]} {valid[4:8]} {valid[8:]}"
    bad = valid[:-1] + str((int(valid[-1]) + 1) % 10)
    spans = aadhaar_detector().detect(f"Aadhaar: {spaced}. Backup {bad}.")
    assert values_of(spans) == [spaced]
    assert spans[0].entity_type == ENTITY_AADHAAR
    assert spans[0].confidence == pytest.approx(0.95)


def test_luhn_and_card_brand():
    assert luhn_valid("4111111111111111")
    assert not luhn_valid("4111111111111112")
    assert card_brand("4111111111111111") == "VISA"
    assert card_brand("5555555555554444") == "MASTERCARD"
    assert card_brand("378282246310005") == "AMEX"
    assert card_brand("6011111111111117") == "DISCOVER"
    assert card_brand("1234567890123") is None


def test_card_detector_accepts_luhn_valid_numbers_with_separators():
    card = make_card("411111111111111")
    grouped = f"{card[:4]} {card[4:8]} {card[8:12]} {card[12:]}"
    text = f"Charged {grouped} on Monday, reference 20261222."
    spans = card_detector().detect(text)
    assert values_of(spans) == [grouped]
    assert spans[0].confidence == pytest.approx(0.95)


def test_card_detector_rejects_luhn_failures_and_short_runs():
    text = "Card 4111 1111 1111 1112 and order 12345678."
    assert card_detector().detect(text) == []


def test_card_unknown_prefix_gets_lower_confidence():
    number = make_card("1234567890123")
    spans = card_detector().detect(f"ref {number}")
    assert len(spans) == 1
    assert spans[0].confidence == pytest.approx(0.75)


# ---------------------------------------------------------------------------
# IBAN
# ---------------------------------------------------------------------------


def test_iban_helper_reproduces_a_published_example():
    assert make_iban("DE", "370400440532013000") == "DE89370400440532013000"
    assert iban_checksum_valid("DE89370400440532013000")
    assert iban_checksum_valid("de89 3704 0044 0532 0130 00")


def test_iban_checksum_rejects_altered_digits_and_bad_lengths():
    valid = make_iban("GB", "WEST12345698765432")
    assert iban_checksum_valid(valid)
    altered = valid[:-1] + str((int(valid[-1]) + 3) % 10)
    assert not iban_checksum_valid(altered)
    assert not iban_checksum_valid("DE89")
    assert not iban_checksum_valid("1234370400440532013000")


def test_iban_detector_handles_compact_and_grouped_forms():
    iban = make_iban("DE", "370400440532013000")
    grouped = "DE89 3704 0044 0532 0130 00"
    text = f"Pay to {iban} or {grouped}; invalid DE89 1111 2222 3333 4444 55."
    spans = iban_detector().detect(text)
    assert values_of(spans) == [iban, grouped]
    assert all(span.entity_type == ENTITY_IBAN for span in spans)


# ---------------------------------------------------------------------------
# Other detectors
# ---------------------------------------------------------------------------


def test_email_detection_and_confidence():
    text = "Write to priya.sharma+work@example.co.in or ops@example.com."
    spans = email_detector().detect(text)
    assert values_of(spans) == ["priya.sharma+work@example.co.in", "ops@example.com"]
    assert all(span.confidence == pytest.approx(0.98) for span in spans)


def test_indian_phone_forms_and_rejections():
    text = "Call +91 98765 43210, 09876543210 or 9876543210. Order 1234567890 is not a phone."
    spans = indian_phone_detector().detect(text)
    assert values_of(spans) == ["+91 98765 43210", "09876543210", "9876543210"]
    assert spans[0].confidence == pytest.approx(0.92)
    assert spans[1].confidence == pytest.approx(0.85)
    assert spans[2].confidence == pytest.approx(0.8)


def test_international_phone_detection():
    from backend.redaction import international_phone_detector

    spans = international_phone_detector().detect("Reach me at +44 20 7946 0958 today.")
    assert values_of(spans) == ["+44 20 7946 0958"]
    assert spans[0].entity_type == ENTITY_PHONE


def test_pan_structure_detection():
    spans = pan_detector().detect("PAN ABCPE1234F and fake ABCXE1234F in notes.")
    assert values_of(spans) == ["ABCPE1234F"]
    assert spans[0].entity_type == ENTITY_PAN


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("SSN 123-45-6789 on file", ["123-45-6789"]),
        ("area 000-12-3456 is invalid", []),
        ("area 666-12-3456 is invalid", []),
        ("area 900-12-3456 is invalid", []),
        ("group 123-00-6789 is invalid", []),
        ("serial 123-45-0000 is invalid", []),
    ],
)
def test_ssn_rules(text: str, expected: list[str]):
    assert values_of(ssn_detector().detect(text)) == expected


def test_ipv4_detection_and_exclusions():
    text = "Hosts 10.0.0.1 and 192.168.10.20; bad 256.1.1.1; broadcast 255.255.255.255."
    spans = ipv4_detector().detect(text)
    assert values_of(spans) == ["10.0.0.1", "192.168.10.20"]
    loopback = ipv4_detector().detect("loopback 127.0.0.1")
    assert loopback[0].confidence == pytest.approx(0.6)


def test_literal_detector_respects_word_boundaries():
    detector = literal_detector("Ann", "PERSON")
    spans = detector.detect("Ann met Annual Report authors; ann wrote it.")
    assert values_of(spans) == ["Ann", "ann"]
    case_sensitive = literal_detector("Ann", "PERSON", case_sensitive=True)
    assert values_of(case_sensitive.detect("ann and Ann")) == ["Ann"]


def test_literal_detector_rejects_blank_terms():
    with pytest.raises(ValueError):
        literal_detector("   ", "CUSTOM")


def test_detect_entities_returns_sorted_spans_from_all_detectors():
    aadhaar = make_aadhaar("23456789012")
    text = f"mail a@b.io, aadhaar {aadhaar}, host 10.1.1.1"
    spans = detect_entities(text)
    assert [span.start for span in spans] == sorted(span.start for span in spans)
    kinds = {span.entity_type for span in spans}
    assert {ENTITY_EMAIL, ENTITY_AADHAAR, ENTITY_IPV4} <= kinds


def test_span_rejects_invalid_bounds_and_confidence():
    with pytest.raises(ValueError):
        Span(5, 5, ENTITY_EMAIL, "", 0.9, "x")
    with pytest.raises(ValueError):
        Span(0, 3, ENTITY_EMAIL, "abc", 1.5, "x")
    with pytest.raises(ValueError):
        Span(0, 3, ENTITY_EMAIL, "ab", 0.5, "x")


def test_span_repr_hides_raw_value():
    span = Span(0, 10, ENTITY_PHONE, "9876543210", 0.8, "phone_in")
    assert "9876543210" not in repr(span)


# ---------------------------------------------------------------------------
# Overlap resolution
# ---------------------------------------------------------------------------


def make_span(start: int, end: int, entity: str, confidence: float = 0.9) -> Span:
    return Span(start, end, entity, "x" * (end - start), confidence, "test")


def test_higher_priority_entity_wins_an_overlap():
    phone = make_span(0, 10, ENTITY_PHONE)
    aadhaar = make_span(2, 14, ENTITY_AADHAAR)
    kept = resolve_overlaps([phone, aadhaar])
    assert [span.entity_type for span in kept] == [ENTITY_AADHAAR]


def test_longer_span_wins_when_priority_is_equal():
    short = make_span(0, 5, ENTITY_EMAIL)
    long = make_span(3, 12, ENTITY_EMAIL)
    kept = resolve_overlaps([short, long])
    assert [(span.start, span.end) for span in kept] == [(3, 12)]


def test_confidence_breaks_ties_between_equal_length_spans():
    weak = make_span(0, 6, ENTITY_PHONE, confidence=0.6)
    strong = make_span(0, 6, ENTITY_PHONE, confidence=0.9)
    kept = resolve_overlaps([weak, strong])
    assert kept == [strong]


def test_non_overlapping_spans_are_all_kept_in_order():
    spans = [make_span(20, 25, ENTITY_SSN), make_span(0, 4, ENTITY_EMAIL), make_span(10, 15, ENTITY_PHONE)]
    kept = resolve_overlaps(spans)
    assert [span.start for span in kept] == [0, 10, 20]


def test_adjacent_spans_do_not_count_as_overlapping():
    first = make_span(0, 5, ENTITY_EMAIL)
    second = make_span(5, 9, ENTITY_EMAIL)
    assert len(resolve_overlaps([first, second])) == 2


def test_priority_order_and_custom_types():
    assert priority_for(ENTITY_AADHAAR) > priority_for(ENTITY_PHONE) > priority_for(ENTITY_IPV4)
    assert priority_for("PROJECT_CODE") > priority_for(ENTITY_AADHAAR)


def test_overlapping_detectors_produce_one_audit_entry_per_region():
    aadhaar = make_aadhaar("23456789012")
    text = f"id {aadhaar} end"
    result = Redactor().redact(text)
    assert result.total == 1
    assert result.counts == {ENTITY_AADHAAR: 1}


# ---------------------------------------------------------------------------
# Masking strategies
# ---------------------------------------------------------------------------


def test_full_mask_and_keep_last_4_keep_layout():
    card = make_card("411111111111111")
    grouped = f"{card[:4]} {card[4:8]} {card[8:12]} {card[12:]}"
    assert mask_full(grouped) == "*" * len(grouped)
    kept = mask_keep_last(grouped)
    assert kept == f"**** **** **** {card[-4:]}"
    assert mask_keep_last("ab") == "**"
    assert mask_keep_last("12-34") == "*****"
    assert mask_keep_last("123-456") == "**3-456"
    with pytest.raises(ValueError):
        mask_keep_last("abcd", visible=-1)


def test_keep_last_4_strategy_through_policy():
    card = make_card("411111111111111")
    policy = RedactionPolicy(
        document_type="invoice",
        rules=(EntityRule(ENTITY_CREDIT_CARD, strategy=Strategy.KEEP_LAST_4),),
    )
    result = Redactor(policy=policy).redact(f"card {card}")
    assert result.text == f"card {'*' * 12}{card[-4:]}"
    assert result.audit[0].strategy == "keep_last_4"


def test_full_mask_strategy_through_policy():
    email = "ops@example.com"
    policy = RedactionPolicy(
        document_type="x",
        default_strategy=Strategy.FULL_MASK,
    )
    result = Redactor(policy=policy).redact(f"mail {email}")
    assert result.text == f"mail {'*' * len(email)}"


def test_token_strategy_is_stable_across_repeats_and_formats():
    text = (
        "a@x.com wrote, then b@y.com, then A@X.com again. "
        "Call +91 98765 43210 or +919876543210 later."
    )
    result = Redactor().redact(text)
    assert result.text == (
        "[EMAIL_1] wrote, then [EMAIL_2], then [EMAIL_1] again. "
        "Call [PHONE_1] or [PHONE_1] later."
    )
    assert result.counts == {ENTITY_EMAIL: 3, ENTITY_PHONE: 2}


def test_token_vault_shared_across_calls_keeps_one_document_consistent():
    vault = TokenVault()
    redactor = Redactor()
    first = redactor.redact("contact a@x.com", vault=vault)
    second = redactor.redact("again a@x.com and c@z.org", vault=vault)
    assert first.text == "contact [EMAIL_1]"
    assert second.text == "again [EMAIL_1] and [EMAIL_2]"
    assert len(vault) == 2
    assert vault.distinct_counts() == {ENTITY_EMAIL: 2}


def test_fresh_vault_per_call_restarts_numbering():
    redactor = Redactor()
    assert redactor.redact("a@x.com").text == "[EMAIL_1]"
    assert redactor.redact("b@x.com").text == "[EMAIL_1]"


def test_hash_strategy_is_keyed_and_deterministic():
    policy = RedactionPolicy(document_type="support_log", default_strategy=Strategy.HASH)
    key_a = b"k" * 16
    key_b = b"j" * 16
    first = Redactor(policy=policy, hash_key=key_a).redact("user a@x.com").text
    again = Redactor(policy=policy, hash_key=key_a).redact("user a@x.com").text
    other = Redactor(policy=policy, hash_key=key_b).redact("user a@x.com").text
    assert first == again
    assert first != other
    assert first.startswith("user [EMAIL:") and first.endswith("]")
    assert "a@x.com" not in first


def test_hash_strategy_requires_a_sufficiently_long_key():
    policy = RedactionPolicy(document_type="x", default_strategy=Strategy.HASH)
    with pytest.raises(RedactionError):
        Redactor(policy=policy, hash_key=b"short")
    with pytest.raises(RedactionError):
        Redactor(policy=policy).redact("a@x.com")


def test_normalize_value_collapses_equivalent_spellings():
    assert normalize_value(ENTITY_PHONE, "+91 98765-43210") == normalize_value(ENTITY_PHONE, "+919876543210")
    assert normalize_value(ENTITY_EMAIL, "A@X.COM ") == "a@x.com"
    assert normalize_value(ENTITY_IBAN, "de89 3704") == "DE893704"


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------


def test_policy_from_dict_builds_rules_and_lists():
    policy = RedactionPolicy.from_dict(
        {
            "document_type": "invoice",
            "description": "invoices",
            "default_strategy": "hash",
            "rules": [
                {"entity_type": "EMAIL", "strategy": "token", "min_confidence": 0.9},
                {"entity_type": "IPV4", "enabled": False},
            ],
            "allow": ["support@example.com"],
            "deny": [{"term": "Project Falcon", "entity_type": "PROJECT"}],
        }
    )
    assert policy.document_type == "invoice"
    assert policy.strategy_for("PHONE") is Strategy.HASH
    assert policy.min_confidence_for("EMAIL") == pytest.approx(0.9)
    assert not policy.is_enabled("IPV4")
    assert policy.is_allowed("Support@Example.com")
    assert policy.denied_terms == (DeniedTerm("Project Falcon", "PROJECT"),)


def test_policy_round_trips_through_to_dict():
    original = RedactionPolicy.from_dict(
        {
            "document_type": "contract",
            "rules": [{"entity_type": "PHONE", "strategy": "keep_last_4", "min_confidence": 0.5}],
            "allow": ["acme"],
            "deny": [{"term": "Zeta"}],
        }
    )
    restored = RedactionPolicy.from_dict(original.to_dict())
    assert restored == original


@pytest.mark.parametrize(
    "data",
    [
        "not a mapping",
        {},
        {"document_type": "Bad Type!"},
        {"document_type": "ok", "unknown": 1},
        {"document_type": "ok", "default_strategy": "shred"},
        {"document_type": "ok", "rules": {"entity_type": "EMAIL"}},
        {"document_type": "ok", "rules": [{"entity_type": "email"}]},
        {"document_type": "ok", "rules": [{"entity_type": "EMAIL", "enabled": "yes"}]},
        {"document_type": "ok", "rules": [{"entity_type": "EMAIL", "min_confidence": 2}]},
        {"document_type": "ok", "rules": [{"entity_type": "EMAIL", "min_confidence": True}]},
        {"document_type": "ok", "rules": [{"entity_type": "EMAIL"}, {"entity_type": "EMAIL"}]},
        {"document_type": "ok", "rules": [{"entity_type": "EMAIL", "colour": "red"}]},
        {"document_type": "ok", "allow": [""]},
        {"document_type": "ok", "allow": ["jane@x.io"], "deny": [{"term": "JANE@x.io"}]},
        {"document_type": "ok", "deny": [{"term": "   "}]},
        {"document_type": "ok", "deny": [{"term": "x", "entity_type": "lower"}]},
    ],
)
def test_policy_from_dict_rejects_invalid_definitions(data):
    with pytest.raises(PolicyError):
        RedactionPolicy.from_dict(data)


def test_disabled_entity_is_left_untouched():
    policy = RedactionPolicy.from_dict(
        {"document_type": "x", "rules": [{"entity_type": "EMAIL", "enabled": False}]}
    )
    text = "mail a@x.com and 10.0.0.1"
    result = Redactor(policy=policy).redact(text)
    assert "a@x.com" in result.text
    assert "[IPV4_1]" in result.text


def test_min_confidence_filters_weaker_spans():
    policy = RedactionPolicy(
        document_type="x",
        rules=(EntityRule(ENTITY_IPV4, min_confidence=0.8),),
    )
    result = Redactor(policy=policy).redact("loopback 127.0.0.1 and host 10.0.0.1")
    assert "127.0.0.1" in result.text
    assert "[IPV4_1]" in result.text


def test_allow_list_exempts_values_from_redaction():
    policy = RedactionPolicy(document_type="x", allowed_values=frozenset({"support@example.com"}))
    result = Redactor(policy=policy).redact("write support@example.com or ceo@example.com")
    assert result.text == "write support@example.com or [EMAIL_1]"
    assert result.total == 1


def test_denied_terms_are_redacted_as_custom_entities():
    policy = RedactionPolicy(
        document_type="x",
        denied_terms=(DeniedTerm("Project Falcon", "PROJECT_CODE"),),
    )
    result = Redactor(policy=policy).redact("Status of project falcon is green")
    assert result.text == "Status of [PROJECT_CODE_1] is green"
    assert result.audit[0].detector == "literal:PROJECT_CODE"


def test_registry_resolves_builtins_and_falls_back_to_default():
    registry = PolicyRegistry.with_built_ins()
    assert "invoice" in registry.document_types()
    assert registry.get("invoice").strategy_for(ENTITY_CREDIT_CARD) is Strategy.KEEP_LAST_4
    assert registry.get("unknown-type") is registry.default
    assert registry.get(None) is registry.default


def test_registry_rejects_duplicate_registration_without_replace():
    registry = PolicyRegistry()
    registry.register_from_dict({"document_type": "legal"})
    with pytest.raises(PolicyError):
        registry.register_from_dict({"document_type": "legal"})
    replaced = registry.register_from_dict({"document_type": "legal", "default_strategy": "hash"}, replace=True)
    assert registry.get("legal") is replaced


def test_rule_index_default_for_unlisted_types_uses_default_strategy():
    policy = RedactionPolicy(document_type="x", default_strategy=Strategy.FULL_MASK)
    rule = policy.rule_for(ENTITY_SSN)
    assert rule.enabled and rule.strategy is Strategy.FULL_MASK


# ---------------------------------------------------------------------------
# Audit trail and structured redaction
# ---------------------------------------------------------------------------


def test_audit_never_contains_raw_values():
    aadhaar = make_aadhaar("23456789012")
    card = make_card("411111111111111")
    text = f"mail ops@example.com phone +91 98765 43210 aadhaar {aadhaar} card {card} ip 10.9.8.7"
    result = Redactor().redact(text)
    serialised = json.dumps(result.audit_dicts())
    for raw in ("ops@example.com", "98765 43210", aadhaar, card, "10.9.8.7"):
        assert raw not in serialised
    assert result.total == 5
    assert all(isinstance(entry, AuditEntry) for entry in result.audit)
    assert all(entry.original_length > 0 for entry in result.audit)


def test_audit_positions_refer_to_the_original_text():
    text = "x a@x.com y"
    result = Redactor().redact(text)
    entry = result.audit[0]
    assert text[entry.start : entry.end] == "a@x.com"


def test_summarize_audit_counts_per_type():
    result = Redactor().redact("a@x.com b@x.com 10.0.0.1")
    assert summarize_audit(result.audit) == {ENTITY_EMAIL: 2, ENTITY_IPV4: 1}


def test_redact_structure_walks_nested_values_and_records_paths():
    email = "ops@example.com"
    payload = {
        "parties": [{"name": "Acme", "email": email}, {"email": "b@x.org"}],
        "meta": {"ip": "10.0.0.5", "count": 3},
        "note": None,
    }
    original_snapshot = json.dumps(payload, sort_keys=True)
    redacted, audit = Redactor().redact_structure(payload)
    assert json.dumps(payload, sort_keys=True) == original_snapshot
    assert redacted["parties"][0]["email"] == "[EMAIL_1]"
    assert redacted["parties"][1]["email"] == "[EMAIL_2]"
    assert redacted["meta"]["ip"] == "[IPV4_1]"
    assert redacted["meta"]["count"] == 3
    assert redacted["note"] is None
    paths = {entry.path for entry in audit}
    assert paths == {"parties.0.email", "parties.1.email", "meta.ip"}


def test_redact_structure_keeps_tokens_consistent_across_fields():
    payload = {"a": "x@y.com", "b": ["x@y.com", "z@y.com"]}
    redacted, _ = Redactor().redact_structure(payload)
    assert redacted == {"a": "[EMAIL_1]", "b": ["[EMAIL_1]", "[EMAIL_2]"]}


def test_redact_rejects_non_string_input():
    with pytest.raises(TypeError):
        Redactor().redact(12345)  # type: ignore[arg-type]


def test_redact_text_convenience_and_empty_input():
    assert redact_text("nothing sensitive here") == "nothing sensitive here"
    assert Redactor().redact("").text == ""


def test_default_detectors_cover_every_built_in_type():
    types = {detector.entity_type for detector in default_detectors()}
    assert types == {
        ENTITY_AADHAAR,
        ENTITY_PAN,
        ENTITY_CREDIT_CARD,
        ENTITY_IBAN,
        ENTITY_SSN,
        ENTITY_EMAIL,
        ENTITY_PHONE,
        ENTITY_IPV4,
    }


def test_detector_min_confidence_drops_low_confidence_matches():
    spans = default_detectors(min_confidence=0.9)
    loopback = [d for d in spans if d.name == "ipv4"][0].detect("127.0.0.1")
    assert loopback == []
