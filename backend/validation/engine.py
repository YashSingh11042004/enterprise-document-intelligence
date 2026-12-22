"""Run field and cross-field rules against an extracted document.

A :class:`RuleSet` bundles :class:`FieldRule` objects (one field, optional validator,
optional ``required`` flag) with cross-field rules from :mod:`.cross_field`.
:class:`ValidationEngine` runs the set and returns a :class:`ValidationReport`.

Scoring: every executed check counts once. A passing check adds nothing to the
penalty, each error adds 1 and each warning adds 0.5. The score is
``100 * (1 - penalty / checks)``, clamped to [0, 100]. A document with no executed
checks scores 100 and passes.
"""
from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from .cross_field import CROSS_FIELD_RULES, CrossRule
from .rules import (
    VALIDATORS_BY_NAME,
    FieldValidator,
    Severity,
    ValidationIssue,
    check_luhn,
)

logger = logging.getLogger(__name__)

WARNING_WEIGHT = 0.5


@dataclass(frozen=True)
class FieldRule:
    """A check on one document field.

    Attributes:
        field: Key in the extracted document.
        validator: Optional ``(value, field) -> ValidationIssue | None`` function.
        required: When true, a missing or blank value is an issue.
        severity: Severity given to issues this rule produces.
    """

    field: str
    validator: FieldValidator | None = None
    required: bool = False
    severity: Severity = Severity.ERROR

    def __post_init__(self) -> None:
        if not isinstance(self.field, str) or not self.field.strip():
            raise ValueError("FieldRule.field must be a non-empty string")
        if not isinstance(self.severity, Severity):
            raise TypeError("FieldRule.severity must be a Severity")


@dataclass(frozen=True)
class RuleSet:
    """A named collection of field rules and cross-field rules."""

    name: str
    field_rules: tuple[FieldRule, ...] = ()
    cross_rules: tuple[tuple[str, CrossRule], ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("RuleSet.name must be a non-empty string")
        seen: set[str] = set()
        for rule in self.field_rules:
            if rule.field in seen:
                raise ValueError(f"duplicate field rule for {rule.field!r}")
            seen.add(rule.field)
        names = [name for name, _ in self.cross_rules]
        if len(set(names)) != len(names):
            raise ValueError("cross-field rule names must be unique")


@dataclass(frozen=True)
class ValidationReport:
    """The outcome of running a :class:`RuleSet` on one document."""

    ruleset: str
    errors: tuple[ValidationIssue, ...] = ()
    warnings: tuple[ValidationIssue, ...] = ()
    checks: int = 0

    @property
    def passed(self) -> bool:
        """True when there are no errors. Warnings do not fail a document."""
        return not self.errors

    @property
    def score(self) -> float:
        """Quality score from 0 to 100, see the module docstring for the formula."""
        if self.checks == 0:
            return 100.0
        penalty = len(self.errors) + WARNING_WEIGHT * len(self.warnings)
        value = 100.0 * (1.0 - penalty / self.checks)
        return round(max(0.0, min(100.0, value)), 2)

    @property
    def issues(self) -> tuple[ValidationIssue, ...]:
        """All issues, errors first, in the order they were found."""
        return self.errors + self.warnings


def _is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _classify(issues: list[ValidationIssue]) -> tuple[tuple[ValidationIssue, ...], tuple[ValidationIssue, ...]]:
    errors = tuple(issue for issue in issues if issue.severity is Severity.ERROR)
    warnings = tuple(issue for issue in issues if issue.severity is Severity.WARNING)
    return errors, warnings


class ValidationEngine:
    """Executes a :class:`RuleSet`. Instances are cheap and safe to reuse."""

    def __init__(self, ruleset: RuleSet) -> None:
        if not isinstance(ruleset, RuleSet):
            raise TypeError("ValidationEngine expects a RuleSet")
        self._ruleset = ruleset

    @property
    def ruleset(self) -> RuleSet:
        """The rule set this engine runs."""
        return self._ruleset

    def _run_field_rule(self, rule: FieldRule, value: Any) -> tuple[int, list[ValidationIssue]]:
        """Return ``(checks_executed, issues)`` for one field."""
        if rule.validator is None:
            return (1 if rule.required else 0), []
        try:
            issue = rule.validator(value, rule.field)
        except (ValueError, TypeError, ArithmeticError) as exc:
            logger.warning("validator for %s raised %s", rule.field, exc)
            failure = ValidationIssue(rule.field, "validator_error", f"validator failed: {exc}", rule.severity)
            return 1, [failure]
        if issue is None:
            return 1, []
        return 1, [replace(issue, severity=rule.severity)]

    def run(self, document: Mapping[str, Any]) -> ValidationReport:
        """Validate ``document`` and return a report.

        Raises:
            TypeError: If ``document`` is not a mapping.
        """
        if not isinstance(document, Mapping):
            raise TypeError(f"document must be a mapping, got {type(document).__name__}")
        issues: list[ValidationIssue] = []
        checks = 0
        for rule in self._ruleset.field_rules:
            value = document.get(rule.field)
            if _is_missing(value):
                if rule.required:
                    checks += 1
                    issues.append(ValidationIssue(
                        rule.field, "required", f"{rule.field} is required", rule.severity,
                    ))
                continue
            executed, found = self._run_field_rule(rule, value)
            checks += executed
            issues.extend(found)

        for name, cross_rule in self._ruleset.cross_rules:
            checks += 1
            try:
                found = list(cross_rule(document))
            except (ValueError, TypeError, ArithmeticError) as exc:
                logger.warning("cross-field rule %s raised %s", name, exc)
                found = [ValidationIssue(name, "rule_error", f"rule {name} failed: {exc}", Severity.WARNING)]
            issues.extend(found)

        errors, warnings = _classify(issues)
        logger.debug("ruleset %s: %d checks, %d errors, %d warnings", self._ruleset.name, checks, len(errors), len(warnings))
        return ValidationReport(
            ruleset=self._ruleset.name,
            errors=errors,
            warnings=warnings,
            checks=checks,
        )


def validate_document(document: Mapping[str, Any], ruleset: RuleSet) -> ValidationReport:
    """Shorthand for ``ValidationEngine(ruleset).run(document)``."""
    return ValidationEngine(ruleset).run(document)


def invoice_ruleset() -> RuleSet:
    """Rules for invoices: identifiers, contact details, bank codes and money checks."""
    field_rules = (
        FieldRule("invoice_number", required=True),
        FieldRule("issue_date", required=True),
        FieldRule("total_amount", required=True),
        FieldRule("vendor_gstin", VALIDATORS_BY_NAME["gstin"]),
        FieldRule("vendor_pan", VALIDATORS_BY_NAME["pan"]),
        FieldRule("vendor_email", VALIDATORS_BY_NAME["email"]),
        FieldRule("vendor_phone", VALIDATORS_BY_NAME["phone"]),
        FieldRule("bank_iban", VALIDATORS_BY_NAME["iban"], severity=Severity.WARNING),
        FieldRule("bank_ifsc", VALIDATORS_BY_NAME["ifsc"], severity=Severity.WARNING),
        FieldRule("postal_code", VALIDATORS_BY_NAME["pin_code"], severity=Severity.WARNING),
    )
    return RuleSet(name="invoice", field_rules=field_rules, cross_rules=CROSS_FIELD_RULES)


def id_document_ruleset() -> RuleSet:
    """Rules for identity documents: a Luhn-checked number, a PAN and dates."""
    field_rules = (
        FieldRule("document_number", required=True),
        FieldRule("full_name", required=True),
        FieldRule("date_of_birth", required=True),
        FieldRule("pan_number", VALIDATORS_BY_NAME["pan"]),
        FieldRule("card_number", check_luhn, severity=Severity.WARNING),
    )
    return RuleSet(name="id_document", field_rules=field_rules, cross_rules=CROSS_FIELD_RULES)


__all__ = [
    "FieldRule",
    "RuleSet",
    "ValidationEngine",
    "ValidationReport",
    "WARNING_WEIGHT",
    "id_document_ruleset",
    "invoice_ruleset",
    "validate_document",
]
