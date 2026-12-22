"""Unit conversion for length, mass and volume using exact Decimal factors.

Every unit is stored as a multiplier to its dimension's base unit (metre,
kilogram or litre). Factors for imperial and US customary units are the
exact international definitions, so conversions such as feet to metres do not
accumulate binary floating point error.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal, localcontext

logger = logging.getLogger(__name__)

LENGTH = "length"
MASS = "mass"
VOLUME = "volume"

# Multipliers to the base unit of each dimension (metre, kilogram, litre).
UNIT_FACTORS: dict[str, dict[str, Decimal]] = {
    LENGTH: {
        "mm": Decimal("0.001"),
        "cm": Decimal("0.01"),
        "m": Decimal("1"),
        "km": Decimal("1000"),
        "in": Decimal("0.0254"),
        "ft": Decimal("0.3048"),
        "yd": Decimal("0.9144"),
        "mi": Decimal("1609.344"),
    },
    MASS: {
        "mg": Decimal("0.000001"),
        "g": Decimal("0.001"),
        "kg": Decimal("1"),
        "t": Decimal("1000"),
        "oz": Decimal("0.028349523125"),
        "lb": Decimal("0.45359237"),
    },
    VOLUME: {
        "ml": Decimal("0.001"),
        "l": Decimal("1"),
        "kl": Decimal("1000"),
        "fl_oz": Decimal("0.0295735295625"),
        "pt": Decimal("0.4731765882"),
        "qt": Decimal("0.946352946"),
        "gal": Decimal("3.785411784"),
        "m3": Decimal("1000"),
    },
}

# Lower-cased spelling (dots and extra spaces removed) mapped to a canonical symbol.
UNIT_ALIASES: dict[str, str] = {
    "mm": "mm",
    "millimeter": "mm",
    "millimetre": "mm",
    "millimeters": "mm",
    "millimetres": "mm",
    "cm": "cm",
    "centimeter": "cm",
    "centimetre": "cm",
    "centimeters": "cm",
    "centimetres": "cm",
    "m": "m",
    "meter": "m",
    "metre": "m",
    "meters": "m",
    "metres": "m",
    "km": "km",
    "kilometer": "km",
    "kilometre": "km",
    "kilometers": "km",
    "kilometres": "km",
    "in": "in",
    "inch": "in",
    "inches": "in",
    '"': "in",
    "ft": "ft",
    "feet": "ft",
    "foot": "ft",
    "'": "ft",
    "yd": "yd",
    "yard": "yd",
    "yards": "yd",
    "mi": "mi",
    "mile": "mi",
    "miles": "mi",
    "mg": "mg",
    "milligram": "mg",
    "milligrams": "mg",
    "g": "g",
    "gm": "g",
    "gram": "g",
    "grams": "g",
    "kg": "kg",
    "kgs": "kg",
    "kilo": "kg",
    "kilogram": "kg",
    "kilograms": "kg",
    "t": "t",
    "tonne": "t",
    "tonnes": "t",
    "metricton": "t",
    "oz": "oz",
    "ounce": "oz",
    "ounces": "oz",
    "lb": "lb",
    "lbs": "lb",
    "pound": "lb",
    "pounds": "lb",
    "ml": "ml",
    "millilitre": "ml",
    "milliliter": "ml",
    "millilitres": "ml",
    "milliliters": "ml",
    "cc": "ml",
    "l": "l",
    "liter": "l",
    "litre": "l",
    "liters": "l",
    "litres": "l",
    "kl": "kl",
    "kiloliter": "kl",
    "kilolitre": "kl",
    "floz": "fl_oz",
    "fl_oz": "fl_oz",
    "flozs": "fl_oz",
    "pt": "pt",
    "pint": "pt",
    "pints": "pt",
    "qt": "qt",
    "quart": "qt",
    "quarts": "qt",
    "gal": "gal",
    "gallon": "gal",
    "gallons": "gal",
    "m3": "m3",
    "m^3": "m3",
    "cum": "m3",
    "cubicmeter": "m3",
    "cubicmetre": "m3",
}

_QUANTITY_RE = re.compile(r"^\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*(.+?)\s*$")


class UnitError(ValueError):
    """Raised when a unit is unknown or a value cannot be interpreted."""


class IncompatibleUnitsError(UnitError):
    """Raised when converting between units of different dimensions."""


@dataclass(frozen=True)
class Quantity:
    """A decimal value with a canonical unit symbol."""

    value: Decimal
    unit: str

    def __post_init__(self) -> None:
        if not isinstance(self.value, Decimal):
            raise TypeError("Quantity.value must be a Decimal")
        if not self.value.is_finite():
            raise UnitError("Quantity.value must be finite")
        _, dimension = resolve_unit(self.unit)
        logger.debug("created quantity %s %s (%s)", self.value, self.unit, dimension)

    @property
    def dimension(self) -> str:
        """Dimension name such as ``length``, ``mass`` or ``volume``."""
        return resolve_unit(self.unit)[1]

    def to(self, unit: str, *, places: int | None = None) -> Quantity:
        """Return this quantity expressed in ``unit``."""
        return Quantity(convert(self.value, self.unit, unit, places=places), resolve_unit(unit)[0])


def resolve_unit(name: str) -> tuple[str, str]:
    """Map a unit name or symbol to ``(canonical_symbol, dimension)``.

    Matching ignores case, dots, and surrounding whitespace, so ``"Ft."``,
    ``"feet"`` and ``"FT"`` all resolve to ``("ft", "length")``.

    Raises:
        UnitError: If the name is not a known unit.
    """
    if not isinstance(name, str):
        raise TypeError(f"unit must be a str, got {type(name).__name__}")
    key = name.strip().lower().replace(".", "").replace(" ", "")
    if key not in UNIT_ALIASES:
        raise UnitError(f"unknown unit: {name!r}")
    canonical = UNIT_ALIASES[key]
    for dimension, table in UNIT_FACTORS.items():
        if canonical in table:
            return canonical, dimension
    raise UnitError(f"unit {canonical!r} has no conversion factor")


def _to_decimal(value: object) -> Decimal:
    """Coerce an input to Decimal, refusing binary floats that lose precision."""
    if isinstance(value, bool):
        raise TypeError("booleans are not numeric values")
    if isinstance(value, float):
        raise TypeError("pass Decimal, int or str values; floats lose precision")
    if isinstance(value, Decimal):
        result = value
    elif isinstance(value, (int, str)):
        try:
            result = Decimal(value.replace(",", "") if isinstance(value, str) else value)
        except ArithmeticError as exc:
            raise UnitError(f"not a number: {value!r}") from exc
    else:
        raise TypeError(f"unsupported value type: {type(value).__name__}")
    if not result.is_finite():
        raise UnitError("value must be finite")
    return result


def convert(
    value: Decimal | int | str,
    from_unit: str,
    to_unit: str,
    *,
    places: int | None = None,
) -> Decimal:
    """Convert ``value`` from one unit to another of the same dimension.

    Args:
        value: Amount in ``from_unit``. Floats are rejected on purpose.
        from_unit: Source unit name or symbol.
        to_unit: Target unit name or symbol.
        places: Optional number of decimal places to round to (half-up).

    Raises:
        IncompatibleUnitsError: If the units measure different dimensions.
        UnitError: If a unit is unknown or the value is not a finite number.
    """
    amount = _to_decimal(value)
    source, source_dim = resolve_unit(from_unit)
    target, target_dim = resolve_unit(to_unit)
    if source_dim != target_dim:
        raise IncompatibleUnitsError(
            f"cannot convert {source} ({source_dim}) to {target} ({target_dim})"
        )
    if places is not None and (isinstance(places, bool) or places < 0):
        raise ValueError("places must be a non-negative integer")
    factors = UNIT_FACTORS[source_dim]
    with localcontext() as ctx:
        ctx.prec = 50
        result = amount * factors[source] / factors[target]
    if places is not None:
        result = result.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    return result


def parse_quantity(text: str) -> Quantity:
    """Parse strings such as ``"5.5 ft"``, ``"1,250 kg"`` or ``"2 gallons"``.

    The numeric part may contain thousands separators. Anything after the number
    is treated as the unit and must resolve through :func:`resolve_unit`.

    Raises:
        UnitError: If the number or the unit cannot be read.
    """
    if not isinstance(text, str):
        raise TypeError(f"expected str, got {type(text).__name__}")
    match = _QUANTITY_RE.match(text)
    if match is None:
        raise UnitError(f"expected '<number> <unit>', got {text!r}")
    number_text, unit_text = match.group(1), match.group(2)
    number = _to_decimal(number_text.replace(",", ""))
    canonical, _ = resolve_unit(unit_text)
    return Quantity(number, canonical)


def sum_quantities(quantities: Iterable[Quantity], unit: str) -> Decimal:
    """Sum quantities after converting each one to ``unit``.

    An empty iterable gives ``Decimal("0")`` so callers never need a special case.
    """
    total = Decimal("0")
    for quantity in quantities:
        if not isinstance(quantity, Quantity):
            raise TypeError("sum_quantities expects Quantity instances")
        total += convert(quantity.value, quantity.unit, unit)
    return total


def units_for_dimension(dimension: str) -> tuple[str, ...]:
    """Return the canonical unit symbols of a dimension, sorted alphabetically."""
    if dimension not in UNIT_FACTORS:
        raise UnitError(f"unknown dimension: {dimension!r}")
    return tuple(sorted(UNIT_FACTORS[dimension]))


__all__ = [
    "IncompatibleUnitsError",
    "LENGTH",
    "MASS",
    "Quantity",
    "UNIT_ALIASES",
    "UNIT_FACTORS",
    "UnitError",
    "VOLUME",
    "convert",
    "parse_quantity",
    "resolve_unit",
    "sum_quantities",
    "units_for_dimension",
]
