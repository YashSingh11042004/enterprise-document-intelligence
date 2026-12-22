"""Tests for backend.normalization: dates, money, numbers, text and units."""
from __future__ import annotations

import datetime as dt
import os
import sys
from decimal import Decimal

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from backend.normalization.dates import (  # noqa: E402
    AmbiguityPolicy,
    DateParseError,
    MONTH_LOOKUP,
    is_ambiguous_numeric,
    parse_date,
    try_parse_date,
)
from backend.normalization.money import (  # noqa: E402
    CurrencyMismatchError,
    Money,
    MoneyParseError,
    format_amount,
    format_indian,
    format_money,
    format_western,
    group_integer_digits,
    parse_amount,
    parse_money,
    resolve_currency_code,
    sum_by_currency,
    total_money,
)
from backend.normalization.numbers import (  # noqa: E402
    int_to_roman,
    int_to_words,
    is_roman,
    ordinal_suffix,
    ordinal_to_int,
    roman_to_int,
    words_to_int,
)
from backend.normalization.text import (  # noqa: E402
    clean_address,
    collapse_whitespace,
    fold_accents,
    is_blank,
    normalize_unicode,
    strip_non_printable,
    title_case_name,
)
from backend.normalization.units import (  # noqa: E402
    IncompatibleUnitsError,
    Quantity,
    UnitError,
    convert,
    parse_quantity,
    resolve_unit,
    sum_quantities,
    units_for_dimension,
)

TARGET = dt.date(2024, 3, 5)


# ---------------------------------------------------------------------------
# dates
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text",
    [
        "2024-03-05",
        "2024/03/05",
        "2024.03.05",
        "20240305",
        "March 5 2024",
        "March 5, 2024",
        "Mar 5th, 2024",
        "5 March 2024",
        "5th March 2024",
        "5-Mar-2024",
        "5-Mar-24",
        "Tuesday, March 5th, 2024",
        "  5 mar 2024  ",
        "March-05-2024",
    ],
)
def test_parse_date_accepts_common_formats(text: str) -> None:
    assert parse_date(text) == TARGET


def test_parse_date_handles_full_and_abbreviated_month_names() -> None:
    assert parse_date("Sept 3 2024") == dt.date(2024, 9, 3)
    assert parse_date("Sep 3 2024") == dt.date(2024, 9, 3)
    assert MONTH_LOOKUP["sept"] == 9


def test_ambiguous_numeric_date_raises_by_default() -> None:
    with pytest.raises(DateParseError, match="ambiguous"):
        parse_date("05/03/2024")


def test_dayfirst_policy_reads_day_before_month() -> None:
    assert parse_date("05/03/2024", ambiguous=AmbiguityPolicy.DAYFIRST) == TARGET
    assert parse_date("05/03/2024", ambiguous="dayfirst") == TARGET


def test_monthfirst_policy_reads_month_before_day() -> None:
    assert parse_date("05/03/2024", ambiguous=AmbiguityPolicy.MONTHFIRST) == dt.date(2024, 5, 3)
    assert parse_date("05-03-2024", ambiguous="monthfirst") == dt.date(2024, 5, 3)


def test_unambiguous_numeric_dates_ignore_policy() -> None:
    assert parse_date("13/03/2024") == dt.date(2024, 3, 13)
    assert parse_date("03/13/2024") == dt.date(2024, 3, 13)
    assert parse_date("13/03/2024", ambiguous="monthfirst") == dt.date(2024, 3, 13)


def test_identical_numeric_pair_is_not_ambiguous() -> None:
    assert parse_date("03/03/2024") == dt.date(2024, 3, 3)
    assert is_ambiguous_numeric("03/03/2024") is False


def test_is_ambiguous_numeric_detects_only_real_ambiguity() -> None:
    assert is_ambiguous_numeric("05/03/2024") is True
    assert is_ambiguous_numeric("13/03/2024") is False
    assert is_ambiguous_numeric("2024-03-05") is False
    assert is_ambiguous_numeric("March 5 2024") is False


def test_two_digit_year_pivot() -> None:
    assert parse_date("05-03-24", ambiguous="dayfirst") == TARGET
    assert parse_date("05-03-75", ambiguous="dayfirst") == dt.date(1975, 3, 5)
    assert parse_date("05-03-49", ambiguous="dayfirst", two_digit_pivot=50) == dt.date(2049, 3, 5)
    assert parse_date("05-03-49", ambiguous="dayfirst", two_digit_pivot=40) == dt.date(1949, 3, 5)


@pytest.mark.parametrize(
    "text",
    [
        "31/02/2024",
        "2024-02-30",
        "13/13/2024",
        "February 30 2024",
        "32 January 2024",
    ],
)
def test_nonexistent_dates_raise(text: str) -> None:
    with pytest.raises(DateParseError):
        parse_date(text, ambiguous="dayfirst")


@pytest.mark.parametrize("text", ["", "   ", "hello", "March 2024", "2024 March 5", "Foo 5 2024"])
def test_unrecognized_or_empty_input_raises(text: str) -> None:
    with pytest.raises(DateParseError):
        parse_date(text)


def test_year_outside_supported_range_raises() -> None:
    with pytest.raises(DateParseError, match="outside"):
        parse_date("1800-01-01")


def test_date_and_datetime_objects_pass_through() -> None:
    assert parse_date(TARGET) == TARGET
    assert parse_date(dt.datetime(2024, 3, 5, 14, 30)) == TARGET


def test_non_string_input_is_a_type_error() -> None:
    with pytest.raises(TypeError):
        parse_date(20240305)  # type: ignore[arg-type]


def test_invalid_pivot_and_policy_are_rejected() -> None:
    with pytest.raises(ValueError):
        parse_date("2024-03-05", two_digit_pivot=120)
    with pytest.raises(ValueError):
        parse_date("05/03/2024", ambiguous="sometimes")


def test_try_parse_date_returns_none_on_failure() -> None:
    assert try_parse_date("05/03/2024") is None
    assert try_parse_date("05/03/2024", ambiguous="dayfirst") == TARGET
    assert try_parse_date("not a date") is None


# ---------------------------------------------------------------------------
# money
# ---------------------------------------------------------------------------

def test_parse_money_with_symbols_and_codes() -> None:
    assert parse_money("$1,234.50") == Money(Decimal("1234.50"), "USD")
    assert parse_money("US$ 99") == Money(Decimal("99"), "USD")
    assert parse_money("\u00a3250") == Money(Decimal("250"), "GBP")
    assert parse_money("USD 1,200.00") == Money(Decimal("1200.00"), "USD")
    assert parse_money("1,200 INR") == Money(Decimal("1200"), "INR")
    assert parse_money("\u20ac75.20") == Money(Decimal("75.20"), "EUR")


def test_indian_lakh_grouping_is_parsed() -> None:
    assert parse_money("\u20b91,23,45,678.90") == Money(Decimal("12345678.90"), "INR")
    assert parse_amount("1,23,45,678.90") == Decimal("12345678.90")
    assert parse_money("Rs. 1,23,456") == Money(Decimal("123456"), "INR")
    assert parse_money("Rupees 12,34,567.00") == Money(Decimal("1234567.00"), "INR")


def test_western_grouping_is_parsed() -> None:
    assert parse_money("USD 1,234,567.89") == Money(Decimal("1234567.89"), "USD")
    assert parse_amount("1,234") == Decimal("1234")


def test_negative_amounts_in_parentheses() -> None:
    assert parse_money("(1,234.50) USD") == Money(Decimal("-1234.50"), "USD")
    assert parse_money("$(250.00)") == Money(Decimal("-250.00"), "USD")
    assert parse_money("($250.00)") == Money(Decimal("-250.00"), "USD")
    assert parse_money("(1,23,456.00) INR").is_negative


def test_negative_amounts_with_trailing_or_leading_minus() -> None:
    assert parse_money("1,234.50-", default_currency="INR") == Money(Decimal("-1234.50"), "INR")
    assert parse_money("-\u20b9500") == Money(Decimal("-500"), "INR")
    assert parse_money("$-500") == Money(Decimal("-500"), "USD")
    assert parse_money("\u2212\u20ac40") == Money(Decimal("-40"), "EUR")


def test_default_currency_is_used_when_symbol_is_missing() -> None:
    assert parse_money("1,000.00", default_currency="INR") == Money(Decimal("1000.00"), "INR")
    assert parse_money("1000", default_currency="rs") == Money(Decimal("1000"), "INR")


@pytest.mark.parametrize(
    "text",
    [
        "1,2345.00 USD",
        "12,34,5 INR",
        "1,23,45,67 INR",
        "1234,50 EUR",
        "12.00.00 USD",
        "USD 100 EUR",
        "(12.00 USD",
        "(12.00) -",
        "",
        "   ",
        "abc USD",
        "1, USD",
    ],
)
def test_malformed_money_strings_are_rejected(text: str) -> None:
    with pytest.raises(MoneyParseError):
        parse_money(text)


def test_money_without_any_currency_is_rejected() -> None:
    with pytest.raises(MoneyParseError, match="no currency"):
        parse_money("1,000.00")


def test_unknown_default_currency_is_rejected() -> None:
    with pytest.raises(MoneyParseError):
        parse_money("100", default_currency="ZZZ")


def test_money_addition_subtraction_and_negation() -> None:
    a = Money(Decimal("10.25"), "USD")
    b = Money(Decimal("4.75"), "USD")
    assert a + b == Money(Decimal("15.00"), "USD")
    assert a - b == Money(Decimal("5.50"), "USD")
    assert -a == Money(Decimal("-10.25"), "USD")
    assert (-a).is_negative and not a.is_negative


def test_money_refuses_to_mix_currencies() -> None:
    with pytest.raises(CurrencyMismatchError):
        _ = Money(Decimal("1"), "USD") + Money(Decimal("1"), "EUR")


def test_money_validates_its_fields() -> None:
    with pytest.raises(TypeError):
        Money(1.5, "USD")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Money(Decimal("1"), "usd")
    with pytest.raises(ValueError):
        Money(Decimal("1"), "XYZ")
    with pytest.raises(ValueError):
        Money(Decimal("NaN"), "USD")


def test_rounding_respects_minor_units() -> None:
    assert Money(Decimal("1234.5"), "JPY").rounded() == Money(Decimal("1235"), "JPY")
    assert Money(Decimal("10.005"), "USD").rounded() == Money(Decimal("10.01"), "USD")
    assert Money(Decimal("1.2345"), "KWD").rounded().amount == Decimal("1.235")


def test_sum_by_currency_groups_values() -> None:
    values = [
        Money(Decimal("100.00"), "INR"),
        Money(Decimal("5.50"), "USD"),
        Money(Decimal("-20.00"), "INR"),
        Money(Decimal("0.50"), "USD"),
    ]
    assert sum_by_currency(values) == {"INR": Decimal("80.00"), "USD": Decimal("6.00")}
    assert sum_by_currency([]) == {}


def test_sum_by_currency_rejects_non_money_items() -> None:
    with pytest.raises(TypeError):
        sum_by_currency([Decimal("1")])  # type: ignore[list-item]


def test_total_money_requires_one_currency() -> None:
    assert total_money([Money(Decimal("1"), "EUR"), Money(Decimal("2"), "EUR")]) == Money(Decimal("3"), "EUR")
    with pytest.raises(CurrencyMismatchError):
        total_money([Money(Decimal("1"), "EUR"), Money(Decimal("2"), "GBP")])
    with pytest.raises(ValueError):
        total_money([])


def test_formatting_uses_selected_grouping() -> None:
    assert format_indian(Decimal("12345678.9")) == "1,23,45,678.90"
    assert format_western(Decimal("1234567.5")) == "1,234,567.50"
    assert format_indian(Decimal("-100000")) == "-1,00,000.00"
    assert format_western(Decimal("999.999"), places=2) == "1,000.00"
    assert format_amount(Decimal("1234.6"), places=0) == "1,235"


def test_group_integer_digits_validates_input() -> None:
    assert group_integer_digits("1234567", "indian") == "12,34,567"
    assert group_integer_digits("1234567", "western") == "1,234,567"
    assert group_integer_digits("12", "indian") == "12"
    with pytest.raises(ValueError):
        group_integer_digits("12a")
    with pytest.raises(ValueError):
        group_integer_digits("12", "martian")


def test_format_money_renders_code_and_amount() -> None:
    assert format_money(Money(Decimal("12345678.9"), "INR"), grouping="indian") == "INR 1,23,45,678.90"
    assert format_money(Money(Decimal("1234.5"), "JPY")) == "JPY 1,235"
    assert str(Money(Decimal("5"), "USD")) == "USD 5.00"


@pytest.mark.parametrize(
    ("token", "code"),
    [("$", "USD"), ("US$", "USD"), ("usd", "USD"), ("\u20b9", "INR"), ("Rs.", "INR"), ("rupees", "INR"), ("EURO", "EUR")],
)
def test_currency_resolution(token: str, code: str) -> None:
    assert resolve_currency_code(token) == code


def test_currency_resolution_returns_none_for_unknown_tokens() -> None:
    assert resolve_currency_code("xyz") is None
    assert resolve_currency_code("   ") is None


# ---------------------------------------------------------------------------
# numbers
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("words", "value"),
    [
        ("zero", 0),
        ("seventeen", 17),
        ("twenty five", 25),
        ("twenty-five", 25),
        ("one hundred and five", 105),
        ("one hundred twenty one", 121),
        ("nine hundred ninety-nine", 999),
        ("two thousand five hundred", 2500),
        ("one thousand two hundred and thirty-four", 1234),
        ("two million three hundred thousand", 2_300_000),
        ("one billion", 1_000_000_000),
        ("minus five", -5),
        ("negative twelve", -12),
        ("hundred", 100),
        ("twenty hundred", 2000),
    ],
)
def test_words_to_int_examples(words: str, value: int) -> None:
    assert words_to_int(words) == value


@pytest.mark.parametrize(
    "words",
    [
        "five twenty",
        "twenty twenty",
        "one thousand million",
        "one thousand one thousand",
        "one hundred hundred",
        "one hundred twenty hundred",
        "zero five",
        "banana",
        "",
        "and five",
        "minus",
        "five and",
    ],
)
def test_words_to_int_rejects_invalid_phrases(words: str) -> None:
    with pytest.raises(ValueError):
        words_to_int(words)


@pytest.mark.parametrize(
    "number",
    [0, 1, 7, 19, 20, 42, 99, 100, 101, 999, 1000, 1005, 12345, 1_000_000, 987_654_321, 1_000_000_000_000 - 1, -42, -1000005],
)
def test_int_to_words_round_trips(number: int) -> None:
    assert words_to_int(int_to_words(number)) == number


def test_int_to_words_uses_british_style() -> None:
    assert int_to_words(1234) == "one thousand two hundred and thirty-four"
    assert int_to_words(1005) == "one thousand five"
    assert int_to_words(-1000005) == "minus one million five"


def test_int_to_words_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        int_to_words(10**15)
    with pytest.raises(TypeError):
        int_to_words(1.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        int_to_words(True)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("first", 1),
        ("Third", 3),
        ("twentieth", 20),
        ("twenty-first", 21),
        ("twenty first", 21),
        ("one hundred and first", 101),
        ("one hundred twentieth", 120),
        ("hundredth", 100),
    ],
)
def test_ordinal_words(text: str, value: int) -> None:
    assert ordinal_to_int(text) == value


@pytest.mark.parametrize("text", ["five first", "twenty thirtieth", "banana", "", "hundredth twentieth", "zero first"])
def test_invalid_ordinals_are_rejected(text: str) -> None:
    with pytest.raises(ValueError):
        ordinal_to_int(text)


@pytest.mark.parametrize(
    ("number", "expected"),
    [(1, "1st"), (2, "2nd"), (3, "3rd"), (4, "4th"), (11, "11th"), (12, "12th"), (13, "13th"), (21, "21st"), (101, "101st"), (111, "111th"), (0, "0th")],
)
def test_ordinal_suffix(number: int, expected: str) -> None:
    assert ordinal_suffix(number) == expected


def test_ordinal_suffix_rejects_negative_numbers() -> None:
    with pytest.raises(ValueError):
        ordinal_suffix(-1)


def test_roman_numeral_examples() -> None:
    assert int_to_roman(1994) == "MCMXCIV"
    assert int_to_roman(3999) == "MMMCMXCIX"
    assert int_to_roman(4) == "IV"
    assert roman_to_int("mcmxciv") == 1994
    assert roman_to_int(" XIV ") == 14


def test_roman_numerals_round_trip_across_range() -> None:
    for value in range(1, 3000):
        assert roman_to_int(int_to_roman(value)) == value


@pytest.mark.parametrize("text", ["IIII", "IC", "VV", "MMMM", "IM", "", "ABC", "XLX"])
def test_non_canonical_roman_numerals_are_rejected(text: str) -> None:
    assert is_roman(text) is False
    with pytest.raises(ValueError):
        roman_to_int(text)


def test_roman_bounds_are_enforced() -> None:
    with pytest.raises(ValueError):
        int_to_roman(0)
    with pytest.raises(ValueError):
        int_to_roman(4000)
    assert is_roman("XIV") is True
    assert is_roman("ABC") is False


# ---------------------------------------------------------------------------
# text
# ---------------------------------------------------------------------------

def test_normalize_unicode_removes_invisible_characters_and_folds_nbsp() -> None:
    assert normalize_unicode("\u00a0a\u200bb") == " ab"
    assert normalize_unicode("line1\r\nline2\rline3") == "line1\nline2\nline3"


def test_normalize_unicode_ascii_punctuation_option() -> None:
    assert normalize_unicode("\u201chi\u201d \u2013 ok", ascii_punctuation=True) == '"hi" - ok'
    assert normalize_unicode("\u201chi\u201d") == "\u201chi\u201d"


def test_normalize_unicode_rejects_bad_arguments() -> None:
    with pytest.raises(ValueError):
        normalize_unicode("x", form="NFX")
    with pytest.raises(TypeError):
        normalize_unicode(b"x")  # type: ignore[arg-type]


def test_collapse_whitespace_flat_and_line_preserving() -> None:
    assert collapse_whitespace("  a \t b\n\n c ") == "a b c"
    assert collapse_whitespace("  a  b \n\n\n  c\n \n", keep_newlines=True) == "a b\n\nc"
    assert collapse_whitespace("   \n  ", keep_newlines=True) == ""
    assert collapse_whitespace("", keep_newlines=True) == ""


def test_fold_accents_strips_combining_marks() -> None:
    assert fold_accents("M\u00fcller caf\u00e9") == "Muller cafe"
    assert fold_accents("\u0928\u092e\u0938\u094d\u0924\u0947") == "\u0928\u092e\u0938\u094d\u0924\u0947"


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("LUDWIG VAN BEETHOVEN", "Ludwig van Beethoven"),
        ("osama bin laden", "Osama bin Laden"),
        ("mary-jane o'brien", "Mary-Jane O'Brien"),
        ("mcdonald", "McDonald"),
        ("  ana   de la cruz ", "Ana de la Cruz"),
        ("mohammed al rashid", "Mohammed al Rashid"),
        ("van der berg", "Van der Berg"),
    ],
)
def test_title_case_name_handles_particles(name: str, expected: str) -> None:
    assert title_case_name(name) == expected


def test_title_case_name_empty_input() -> None:
    assert title_case_name("   ") == ""


def test_clean_address_joins_lines_and_expands_abbreviations() -> None:
    assert clean_address("4b  park rd.\napt 7") == "4B Park Road, Apartment 7"
    assert clean_address("12 Lake Ave,\n\n  bengaluru ,, karnataka\n560001") == (
        "12 Lake Avenue, Bengaluru, Karnataka, 560001"
    )


def test_clean_address_empty_or_punctuation_only() -> None:
    assert clean_address("  , \n ,  ") == ""
    assert clean_address("") == ""


def test_strip_non_printable_keeps_tabs_and_newlines() -> None:
    assert strip_non_printable("a\x00b\tc\nd") == "ab\tc\nd"
    with pytest.raises(TypeError):
        strip_non_printable(None)  # type: ignore[arg-type]


def test_is_blank_semantics() -> None:
    assert is_blank(None) is True
    assert is_blank("   ") is True
    assert is_blank("x") is False
    assert is_blank(0) is False


# ---------------------------------------------------------------------------
# units
# ---------------------------------------------------------------------------

def test_length_mass_and_volume_conversions() -> None:
    assert convert("5.5", "ft", "m") == Decimal("1.67640")
    assert convert("1", "mi", "km", places=3) == Decimal("1.609")
    assert convert("1000", "g", "kg") == Decimal("1")
    assert convert("1", "m", "ft", places=4) == Decimal("3.2808")
    assert convert("2", "gallon", "litre", places=3) == Decimal("7.571")
    assert convert("16", "oz", "lb", places=4) == Decimal("1.0000")


def test_conversion_with_decimal_and_int_inputs() -> None:
    assert convert(Decimal("3"), "kg", "g") == Decimal("3000")
    assert convert(2, "km", "m") == Decimal("2000")


def test_incompatible_dimensions_are_rejected() -> None:
    with pytest.raises(IncompatibleUnitsError):
        convert("1", "kg", "m")


def test_float_values_are_rejected_to_protect_precision() -> None:
    with pytest.raises(TypeError):
        convert(1.5, "m", "ft")  # type: ignore[arg-type]


def test_negative_places_are_rejected() -> None:
    with pytest.raises(ValueError):
        convert("1", "m", "ft", places=-1)


def test_resolve_unit_is_forgiving_about_spelling() -> None:
    assert resolve_unit("Feet.") == ("ft", "length")
    assert resolve_unit("cubic metre") == ("m3", "volume")
    assert resolve_unit("LBS") == ("lb", "mass")
    with pytest.raises(UnitError):
        resolve_unit("parsec")


def test_parse_quantity_reads_number_and_unit() -> None:
    assert parse_quantity("1,250 kg") == Quantity(Decimal("1250"), "kg")
    assert parse_quantity("5.5 ft").unit == "ft"
    assert parse_quantity("2 gallons").unit == "gal"
    assert parse_quantity("-3 km").value == Decimal("-3")


def test_parse_quantity_rejects_bad_input() -> None:
    with pytest.raises(UnitError):
        parse_quantity("kg 5")
    with pytest.raises(UnitError):
        parse_quantity("5 parsecs")


def test_quantity_conversion_and_dimension() -> None:
    quantity = Quantity(Decimal("2"), "km")
    assert quantity.dimension == "length"
    assert quantity.to("m") == Quantity(Decimal("2000"), "m")
    with pytest.raises(TypeError):
        Quantity(1.0, "m")  # type: ignore[arg-type]


def test_sum_quantities_converts_before_adding() -> None:
    parts = [Quantity(Decimal("1"), "km"), Quantity(Decimal("500"), "m")]
    assert sum_quantities(parts, "m") == Decimal("1500")
    assert sum_quantities([], "kg") == Decimal("0")
    with pytest.raises(TypeError):
        sum_quantities([Decimal("1")], "m")  # type: ignore[list-item]


def test_units_for_dimension() -> None:
    assert "kg" in units_for_dimension("mass")
    assert list(units_for_dimension("mass")) == sorted(units_for_dimension("mass"))
    with pytest.raises(UnitError):
        units_for_dimension("temperature")
