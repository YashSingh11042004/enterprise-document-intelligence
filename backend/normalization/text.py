"""Text normalization helpers: unicode cleanup, whitespace, personal names and addresses.

The functions in this module are pure and deterministic so they can be used
both on raw OCR output and on values already produced by an extractor.
"""
from __future__ import annotations

import logging
import re
import unicodedata

logger = logging.getLogger(__name__)

VALID_UNICODE_FORMS = ("NFC", "NFD", "NFKC", "NFKD")

# Characters that are invisible in rendered text but break comparisons and regexes.
_INVISIBLE_CHARS = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u2060\ufeff\u00ad"), None)

# ASCII control characters other than tab, newline and carriage return.
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

_PUNCTUATION_MAP = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201a": "'",
        "\u201b": "'",
        "\u2032": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u201e": '"',
        "\u201f": '"',
        "\u2033": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\u2026": "...",
    }
)

_HORIZONTAL_WS_RE = re.compile(r"[ \t\f\v]+")

# Particles that stay lower-case inside a personal name ("Ludwig van Beethoven").
NAME_PARTICLES: frozenset[str] = frozenset(
    {
        "al", "bin", "binti", "da", "das", "de", "del", "della", "den", "der",
        "di", "do", "dos", "du", "el", "ibn", "la", "le", "ben", "van", "von",
        "y",
    }
)

# Abbreviations that are unambiguous inside a postal address.
ADDRESS_ABBREVIATIONS: dict[str, str] = {
    "rd": "Road",
    "ave": "Avenue",
    "blvd": "Boulevard",
    "ln": "Lane",
    "apt": "Apartment",
    "flr": "Floor",
    "bldg": "Building",
    "nr": "Near",
    "opp": "Opposite",
}


def normalize_unicode(
    text: str,
    *,
    form: str = "NFKC",
    ascii_punctuation: bool = False,
) -> str:
    """Normalize unicode, strip invisible characters and unify line endings.

    Args:
        text: Input string.
        form: Unicode normalization form (NFC, NFD, NFKC or NFKD).
        ascii_punctuation: When true, typographic quotes and dashes are replaced
            with their ASCII equivalents.

    Returns:
        The normalized string. Non-breaking spaces become regular spaces because
        NFKC folds them into U+0020.

    Raises:
        TypeError: If ``text`` is not a string.
        ValueError: If ``form`` is not a supported normalization form.
    """
    if not isinstance(text, str):
        raise TypeError(f"expected str, got {type(text).__name__}")
    if form not in VALID_UNICODE_FORMS:
        raise ValueError(f"unsupported unicode form: {form!r}")
    value = unicodedata.normalize(form, text)
    value = value.translate(_INVISIBLE_CHARS)
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = _CONTROL_RE.sub("", value)
    if ascii_punctuation:
        value = value.translate(_PUNCTUATION_MAP)
    return value


def _is_latin_letter(ch: str) -> bool:
    return "LATIN" in unicodedata.name(ch, "")


def fold_accents(text: str) -> str:
    """Remove diacritics from Latin letters so that ``"Muller"`` and ``"Müller"`` compare equal.

    The string is decomposed (NFKD). A combining mark is dropped only when it follows
    a Latin letter. Marks attached to other scripts, such as the Devanagari virama in
    ``"नमस्ते"``, are kept, because removing them would change the word.
    """
    if not isinstance(text, str):
        raise TypeError(f"expected str, got {type(text).__name__}")
    kept: list[str] = []
    for ch in unicodedata.normalize("NFKD", text):
        if unicodedata.combining(ch) and kept and _is_latin_letter(kept[-1]):
            continue
        kept.append(ch)
    return "".join(kept)


def collapse_whitespace(text: str, *, keep_newlines: bool = False) -> str:
    """Collapse runs of whitespace.

    Without ``keep_newlines`` every whitespace run (including newlines) becomes a
    single space and the result is stripped. With ``keep_newlines`` each line is
    trimmed and internal runs of spaces are collapsed, consecutive blank lines are
    reduced to one, and leading or trailing blank lines are removed.
    """
    if not isinstance(text, str):
        raise TypeError(f"expected str, got {type(text).__name__}")
    if not keep_newlines:
        return " ".join(text.split())

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    output: list[str] = []
    previous_blank = False
    for raw_line in normalized.split("\n"):
        line = _HORIZONTAL_WS_RE.sub(" ", raw_line).strip()
        if not line:
            if output and not previous_blank:
                output.append("")
            previous_blank = True
            continue
        output.append(line)
        previous_blank = False
    while output and output[-1] == "":
        output.pop()
    return "\n".join(output)


def _capitalize_simple(part: str) -> str:
    """Capitalize a token that has no hyphen or apostrophe inside it."""
    if not part:
        return part
    if len(part) > 2 and part.startswith("mc"):
        return "Mc" + part[2:].capitalize()
    return part[:1].upper() + part[1:].lower()


def _capitalize_token(token: str) -> str:
    """Capitalize a name token, honouring hyphenated and apostrophe forms."""
    if "-" in token:
        return "-".join(_capitalize_token(piece) for piece in token.split("-"))
    if "'" in token:
        return "'".join(_capitalize_simple(piece) for piece in token.split("'"))
    return _capitalize_simple(token)


def title_case_name(name: str) -> str:
    """Return a personal or company name in natural title case.

    Name particles such as ``van``, ``de``, ``bin`` or ``al`` stay lower-case when
    they are not the first word, so ``"LUDWIG VAN BEETHOVEN"`` becomes
    ``"Ludwig van Beethoven"`` and ``"osama bin laden"`` becomes
    ``"Osama bin Laden"``. Hyphenated names and apostrophes are handled per part
    (``"mary-jane o'brien"`` becomes ``"Mary-Jane O'Brien"``) and ``mc`` prefixes
    are capitalized (``"mcdonald"`` becomes ``"McDonald"``).

    Returns an empty string for empty or whitespace-only input.
    """
    cleaned = collapse_whitespace(normalize_unicode(name, ascii_punctuation=True))
    if not cleaned:
        return ""
    words: list[str] = []
    for index, word in enumerate(cleaned.split(" ")):
        lowered = word.lower()
        if index > 0 and lowered in NAME_PARTICLES:
            words.append(lowered)
        else:
            words.append(_capitalize_token(lowered))
    return " ".join(words)


def _format_address_token(token: str) -> str:
    """Format a single address token: expand abbreviations and fix casing."""
    core = token.rstrip(".,")
    trailing = token[len(core):]
    lowered = core.lower()
    if lowered in ADDRESS_ABBREVIATIONS:
        expansion = ADDRESS_ABBREVIATIONS[lowered]
        return expansion + ("," if "," in trailing else "")
    if not core:
        return trailing
    if any(ch.isdigit() for ch in core):
        return core.upper() + trailing
    return _capitalize_token(lowered) + trailing


def clean_address(address: str) -> str:
    """Turn a multi-line postal address into a tidy single line.

    Line breaks become commas, comma spacing is normalized, repeated commas are
    removed, known abbreviations (``Rd``, ``Ave``, ``Apt``...) are expanded, and
    tokens containing digits are upper-cased so ``"4b"`` becomes ``"4B"``.
    """
    normalized = normalize_unicode(address, ascii_punctuation=True)
    lines = [collapse_whitespace(line) for line in normalized.split("\n")]
    joined = ", ".join(line for line in lines if line)
    joined = re.sub(r"\s*,\s*", ", ", joined)
    joined = re.sub(r"(?:,\s*){2,}", ", ", joined)
    joined = joined.strip(" ,")
    if not joined:
        return ""
    tokens = [_format_address_token(tok) for tok in joined.split(" ") if tok]
    result = " ".join(part for part in tokens if part)
    result = re.sub(r"\s+,", ",", result)
    return result.strip(" ,")


def strip_non_printable(text: str) -> str:
    """Drop control characters while keeping tabs and line breaks."""
    if not isinstance(text, str):
        raise TypeError(f"expected str, got {type(text).__name__}")
    return _CONTROL_RE.sub("", text)


def is_blank(value: object) -> bool:
    """Return True for ``None``, empty strings and whitespace-only strings."""
    if value is None:
        return True
    if isinstance(value, str):
        return not value.strip()
    return False


__all__ = [
    "ADDRESS_ABBREVIATIONS",
    "NAME_PARTICLES",
    "clean_address",
    "collapse_whitespace",
    "fold_accents",
    "is_blank",
    "normalize_unicode",
    "strip_non_printable",
    "title_case_name",
]
