"""Field-level validators for identifiers, contact details and banking codes.

Each public ``check_*`` function has the signature ``(value, field) -> ValidationIssue | None``
so it can be used directly as a field validator in :mod:`backend.validation.engine`.
``None`` and blank strings are *not* failures here: presence is enforced by the
``required`` flag of a rule, not by the format checks.

The ``is_*`` predicates expose the same logic as plain booleans.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable

logger = logging.getLogger(__name__)


class Severity(str, Enum):
    """How serious a validation issue is."""

    ERROR = "error"
    WARNING = "warning"


@dataclass(frozen=True)
class ValidationIssue:
    """A single problem found in a document.

    Attributes:
        field: Name of the field or check the issue belongs to.
        code: Short machine-readable identifier such as ``"invalid_luhn"``.
        message: Human-readable explanation.
        severity: :class:`Severity.ERROR` or :class:`Severity.WARNING`.
    """

    field: str
    code: str
    message: str
    severity: Severity = Severity.ERROR


FieldValidator = Callable[[Any, str], "ValidationIssue | None"]

IBAN_LENGTHS: dict[str, int] = {
    "AD": 24, "AE": 23, "AT": 20, "BE": 16, "CH": 21, "DE": 22, "DK": 18,
    "ES": 24, "FI": 18, "FR": 27, "GB": 22, "IE": 22, "IT": 27, "LU": 20,
    "NL": 18, "NO": 15, "PL": 28, "PT": 25, "SE": 24,
}

PAN_HOLDER_TYPES = frozenset("ABCFGHJLPT")

_GSTIN_CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_GSTIN_RE = re.compile(r"(?:0[1-9]|[1-2][0-9]|3[0-8])[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]")
_PAN_RE = re.compile(r"[A-Z]{5}[0-9]{4}[A-Z]")
_IFSC_RE = re.compile(r"[A-Z]{4}0[A-Z0-9]{6}")
_PIN_RE = re.compile(r"[1-9][0-9]{5}")
_EMAIL_LOCAL_RE = re.compile(r"[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+(?:\.[A-Za-z0-9!#$%&'*+/=?^_`{|}~-]+)*")
_EMAIL_LABEL = r"[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
_EMAIL_DOMAIN_RE = re.compile(rf"(?:{_EMAIL_LABEL}\.)+[A-Za-z]{{2,63}}")
_E164_RE = re.compile(r"\+[1-9][0-9]{7,14}")
_INDIAN_MOBILE_RE = re.compile(r"[2-9][0-9]{9}")


def _as_text(value: Any) -> str | None:
    """Return a stripped string for str and int inputs, or None for other types."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return str(value)
    if isinstance(value, str):
        return value.strip()
    return None


def _is_blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _issue(field: str, code: str, message: str) -> ValidationIssue:
    return ValidationIssue(field=field, code=code, message=message)


def _check(
    value: Any,
    field: str,
    predicate: Callable[[str], bool],
    code: str,
    message: str,
) -> ValidationIssue | None:
    """Shared flow: skip blanks, reject wrong types, then apply the predicate."""
    if _is_blank(value):
        return None
    text = _as_text(value)
    if text is None:
        return _issue(field, "invalid_type", f"{field} must be text, got {type(value).__name__}")
    if not predicate(text):
        return _issue(field, code, message.format(value=text))
    return None


def _strip_separators(text: str, chars: str = " -") -> str:
    """Remove spaces and hyphens used as visual separators in identifiers."""
    return "".join(ch for ch in text if ch not in chars)


# ---------------------------------------------------------------------------
# Luhn (payment card and other check-digit numbers)
# ---------------------------------------------------------------------------

def is_luhn_valid(number: str) -> bool:
    """Return True when the digits of ``number`` satisfy the Luhn mod-10 check.

    Spaces and hyphens are ignored. Strings with fewer than two digits, or with
    non-digit characters after separators are removed, are rejected.
    """
    digits = _strip_separators(number)
    if len(digits) < 2 or not digits.isdigit():
        return False
    total = 0
    for position, char in enumerate(reversed(digits)):
        value = int(char)
        if position % 2 == 1:
            value *= 2
            if value > 9:
                value -= 9
        total += value
    return total % 10 == 0


def check_luhn(value: Any, field: str = "card_number") -> ValidationIssue | None:
    """Validate a number with the Luhn check digit."""
    return _check(value, field, is_luhn_valid, "invalid_luhn", "{value!r} fails the Luhn check")


# ---------------------------------------------------------------------------
# IBAN (ISO 13616, mod-97 check)
# ---------------------------------------------------------------------------

def is_iban_valid(iban: str) -> bool:
    """Return True for a structurally valid IBAN with a correct mod-97 check.

    Spaces are ignored and letters are case-insensitive. For countries in
    :data:`IBAN_LENGTHS` the total length must match the registry length.
    """
    code = re.sub(r"\s+", "", iban).upper()
    if not re.fullmatch(r"[A-Z]{2}[0-9]{2}[A-Z0-9]{11,30}", code):
        return False
    expected = IBAN_LENGTHS.get(code[:2])
    if expected is not None and len(code) != expected:
        return False
    rearranged = code[4:] + code[:4]
    numeric = "".join(str(int(char, 36)) for char in rearranged)
    return int(numeric) % 97 == 1


def check_iban(value: Any, field: str = "iban") -> ValidationIssue | None:
    """Validate an IBAN, including the mod-97 checksum."""
    return _check(value, field, is_iban_valid, "invalid_iban", "{value!r} is not a valid IBAN")


# ---------------------------------------------------------------------------
# PAN (Indian Permanent Account Number)
# ---------------------------------------------------------------------------

def is_pan_valid(pan: str) -> bool:
    """Return True for an Indian PAN: five letters, four digits, one letter.

    The fourth character must be a known holder type (P for individual, C for
    company, and so on) and the fifth is the initial of the holder's surname.
    """
    code = pan.strip().upper()
    if not _PAN_RE.fullmatch(code):
        return False
    return code[3] in PAN_HOLDER_TYPES


def check_pan(value: Any, field: str = "pan") -> ValidationIssue | None:
    """Validate the structure of an Indian PAN."""
    return _check(value, field, is_pan_valid, "invalid_pan", "{value!r} is not a valid PAN")


# ---------------------------------------------------------------------------
# GSTIN (Indian GST identification number, 15 characters with a mod-36 check)
# ---------------------------------------------------------------------------

def gstin_check_character(first_fourteen: str) -> str:
    """Compute the 15th GSTIN character for the first fourteen characters.

    Each character is weighted 1 or 2 alternately from the left. Each weighted
    product is split into quotient and remainder in base 36 and the two parts are
    summed. The check character is the value that brings the sum to a multiple of 36.
    """
    if len(first_fourteen) != 14:
        raise ValueError("GSTIN check character needs exactly 14 characters")
    total = 0
    for index, char in enumerate(first_fourteen):
        value = _GSTIN_CHARSET.index(char)
        product = value * (1 if index % 2 == 0 else 2)
        total += product // 36 + product % 36
    return _GSTIN_CHARSET[(36 - total % 36) % 36]


def is_gstin_valid(gstin: str) -> bool:
    """Return True when a GSTIN has a valid state code, layout and check character."""
    code = gstin.strip().upper()
    if len(code) != 15 or not _GSTIN_RE.fullmatch(code):
        return False
    return gstin_check_character(code[:14]) == code[14]


def check_gstin(value: Any, field: str = "gstin") -> ValidationIssue | None:
    """Validate a GSTIN including its check character."""
    return _check(value, field, is_gstin_valid, "invalid_gstin", "{value!r} is not a valid GSTIN")


# ---------------------------------------------------------------------------
# Email
# ---------------------------------------------------------------------------

def is_email_valid(address: str) -> bool:
    """Practical email syntax check.

    Enforces a local part of at most 64 characters with no leading, trailing or
    doubled dots, and a domain made of labels of up to 63 characters ending in an
    alphabetic top-level domain of at least two letters.
    """
    if address.count("@") != 1:
        return False
    local, domain = address.split("@")
    if not local or len(local) > 64:
        return False
    if not _EMAIL_LOCAL_RE.fullmatch(local):
        return False
    return _EMAIL_DOMAIN_RE.fullmatch(domain) is not None


def check_email(value: Any, field: str = "email") -> ValidationIssue | None:
    """Validate an email address."""
    return _check(value, field, is_email_valid, "invalid_email", "{value!r} is not an email address")


# ---------------------------------------------------------------------------
# Phone numbers
# ---------------------------------------------------------------------------

class PhoneFormatError(ValueError):
    """Raised by :func:`to_e164` when a number cannot be normalized."""


def to_e164(value: str, default_country: str | None = "IN") -> str:
    """Normalize a phone number to E.164 (``+`` followed by up to 15 digits).

    Accepted inputs:

    * International form with a plus sign, for example ``+44 20 7946 0958``.
    * The ``00`` international prefix, for example ``0091 98765 43210``.
    * For ``default_country="IN"``: ten digits starting with 2 to 9, optionally
      prefixed by ``0``, ``91`` or ``+91``. Separators such as spaces, dashes,
      dots and brackets are ignored.

    Raises:
        PhoneFormatError: If the number is malformed or the country is unsupported.
    """
    if not isinstance(value, str):
        raise PhoneFormatError("phone number must be text")
    raw = value.strip()
    if not raw:
        raise PhoneFormatError("empty phone number")
    if not re.fullmatch(r"\+?[0-9\s\-().]+", raw):
        raise PhoneFormatError(f"unexpected characters in {value!r}")
    if raw.startswith("00"):
        raw = "+" + raw[2:]
    if raw.startswith("+"):
        candidate = "+" + re.sub(r"\D", "", raw)
        if _E164_RE.fullmatch(candidate):
            return candidate
        raise PhoneFormatError(f"not a valid international number: {value!r}")
    digits = re.sub(r"\D", "", raw)
    if default_country == "IN":
        if len(digits) == 12 and digits.startswith("91"):
            digits = digits[2:]
        elif len(digits) == 11 and digits.startswith("0"):
            digits = digits[1:]
        if not _INDIAN_MOBILE_RE.fullmatch(digits):
            raise PhoneFormatError(f"not a valid Indian number: {value!r}")
        return "+91" + digits
    if default_country is None:
        raise PhoneFormatError(f"no country code and no default country for {value!r}")
    raise PhoneFormatError(f"unsupported default country: {default_country!r}")


def is_phone_valid(value: str, default_country: str | None = "IN") -> bool:
    """Return True when :func:`to_e164` can normalize ``value``."""
    try:
        to_e164(value, default_country)
    except PhoneFormatError:
        return False
    return True


def check_phone(value: Any, field: str = "phone", default_country: str | None = "IN") -> ValidationIssue | None:
    """Validate a phone number in E.164 or the default country's national format."""
    return _check(
        value,
        field,
        lambda text: is_phone_valid(text, default_country),
        "invalid_phone",
        "{value!r} is not a valid phone number",
    )


# ---------------------------------------------------------------------------
# Indian postal and bank identifiers
# ---------------------------------------------------------------------------

def is_pin_code_valid(pin: str) -> bool:
    """Return True for a six-digit Indian PIN code whose first digit is not zero."""
    return _PIN_RE.fullmatch(pin.strip()) is not None


def check_pin_code(value: Any, field: str = "pin_code") -> ValidationIssue | None:
    """Validate an Indian PIN code."""
    return _check(value, field, is_pin_code_valid, "invalid_pin_code", "{value!r} is not a valid PIN code")


def is_ifsc_valid(ifsc: str) -> bool:
    """Return True for an IFSC code: four letters, a literal zero, then six alphanumerics."""
    return _IFSC_RE.fullmatch(ifsc.strip().upper()) is not None


def check_ifsc(value: Any, field: str = "ifsc") -> ValidationIssue | None:
    """Validate an Indian bank IFSC code."""
    return _check(value, field, is_ifsc_valid, "invalid_ifsc", "{value!r} is not a valid IFSC code")


def check_gstin_or_pan(value: Any, field: str = "tax_id") -> ValidationIssue | None:
    """Accept either a GSTIN or a PAN, as some documents use one field for both."""
    if _is_blank(value):
        return None
    text = _as_text(value)
    if text is None:
        return _issue(field, "invalid_type", f"{field} must be text, got {type(value).__name__}")
    if is_gstin_valid(text) or is_pan_valid(text):
        return None
    return _issue(field, "invalid_tax_id", f"{text!r} is neither a valid GSTIN nor a valid PAN")


VALIDATORS_BY_NAME: dict[str, FieldValidator] = {
    "luhn": check_luhn,
    "iban": check_iban,
    "pan": check_pan,
    "gstin": check_gstin,
    "email": check_email,
    "phone": check_phone,
    "pin_code": check_pin_code,
    "ifsc": check_ifsc,
    "tax_id": check_gstin_or_pan,
}


__all__ = [
    "FieldValidator",
    "IBAN_LENGTHS",
    "PhoneFormatError",
    "Severity",
    "VALIDATORS_BY_NAME",
    "ValidationIssue",
    "check_email",
    "check_gstin",
    "check_gstin_or_pan",
    "check_iban",
    "check_ifsc",
    "check_luhn",
    "check_pan",
    "check_phone",
    "check_pin_code",
    "gstin_check_character",
    "is_email_valid",
    "is_gstin_valid",
    "is_iban_valid",
    "is_ifsc_valid",
    "is_luhn_valid",
    "is_pan_valid",
    "is_phone_valid",
    "is_pin_code_valid",
    "to_e164",
]
