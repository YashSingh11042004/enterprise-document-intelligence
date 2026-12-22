"""Built-in canonical schemas for the document types the classifier recognizes.

The schemas are constructed with :class:`~backend.schema_registry.registry.FieldSpec`
and :class:`~backend.schema_registry.registry.DocumentSchema` and registered in a
fresh :class:`~backend.schema_registry.registry.SchemaRegistry` by
:func:`build_builtin_registry`. Field names here are the names the validation rule
sets in :mod:`backend.validation.engine` expect, so the two packages line up.
"""
from __future__ import annotations

import logging

from ..normalization.money import resolve_currency_code
from .registry import DocumentSchema, FieldSpec, FieldType, SchemaRegistry

logger = logging.getLogger(__name__)

CURRENCY_CHOICES: tuple[str, ...] = (
    "AED", "AUD", "CAD", "CHF", "EUR", "GBP", "INR", "JPY", "SGD", "USD",
)

PAYMENT_METHOD_CHOICES: tuple[str, ...] = (
    "cash", "card", "upi", "netbanking", "wallet", "cheque",
)

ACCOUNT_TYPE_CHOICES: tuple[str, ...] = (
    "savings", "current", "salary", "fixed_deposit", "recurring_deposit",
)

ID_DOCUMENT_TYPE_CHOICES: tuple[str, ...] = (
    "passport", "driving_licence", "national_id", "aadhaar", "pan_card", "voter_id", "other",
)

GENDER_CHOICES: tuple[str, ...] = ("female", "male", "other")


def normalize_currency(value: object) -> str:
    """Map a symbol, word or code such as ``"Rs."`` to an allowed ISO code.

    Raises:
        ValueError: If the value is not a known currency or is outside
            :data:`CURRENCY_CHOICES`.
    """
    if not isinstance(value, str):
        raise ValueError(f"currency must be text, got {type(value).__name__}")
    code = resolve_currency_code(value)
    if code is None or code not in CURRENCY_CHOICES:
        raise ValueError(f"unsupported currency {value!r}")
    return code


def _currency_field() -> FieldSpec:
    return FieldSpec(
        name="currency",
        type=FieldType.ENUM,
        choices=CURRENCY_CHOICES,
        aliases=("currency_code", "ccy"),
        normalizer=normalize_currency,
        description="ISO 4217 currency code",
    )


def invoice_schema() -> DocumentSchema:
    """Schema for tax invoices and commercial invoices."""
    return DocumentSchema(
        name="invoice",
        description="Tax or commercial invoice issued by a seller to a buyer",
        fields=(
            FieldSpec("invoice_number", FieldType.STRING, required=True,
                      aliases=("invoice_no", "invoice_num", "invoice_id", "invoice", "bill_number", "bill_no", "inv_no")),
            FieldSpec("issue_date", FieldType.DATE, required=True,
                      aliases=("invoice_date", "date", "dated", "bill_date", "issued_on")),
            FieldSpec("due_date", FieldType.DATE,
                      aliases=("payment_due", "due_on", "due", "payment_due_date")),
            FieldSpec("vendor_name", FieldType.STRING, required=True,
                      aliases=("seller", "seller_name", "supplier", "from", "vendor", "company", "issued_by")),
            FieldSpec("vendor_gstin", FieldType.STRING,
                      aliases=("gstin", "seller_gstin", "gst_number", "gstin_number", "tax_id")),
            FieldSpec("vendor_pan", FieldType.STRING, aliases=("pan", "pan_number")),
            FieldSpec("vendor_email", FieldType.EMAIL, aliases=("email", "contact_email", "seller_email")),
            FieldSpec("vendor_phone", FieldType.PHONE, aliases=("phone", "mobile", "contact_number", "telephone")),
            FieldSpec("buyer_name", FieldType.STRING,
                      aliases=("bill_to", "customer", "customer_name", "client", "buyer", "sold_to")),
            FieldSpec("postal_code", FieldType.STRING, aliases=("pincode", "pin", "zip", "postcode")),
            _currency_field(),
            FieldSpec("subtotal", FieldType.MONEY, aliases=("sub_total", "net_amount", "taxable_amount")),
            FieldSpec("tax_amount", FieldType.MONEY, aliases=("tax", "gst", "vat", "total_tax", "gst_amount")),
            FieldSpec("total_amount", FieldType.MONEY, required=True,
                      aliases=("total", "grand_total", "amount_due", "invoice_total", "total_payable")),
            FieldSpec("bank_iban", FieldType.STRING, aliases=("iban", "account_iban")),
            FieldSpec("bank_ifsc", FieldType.STRING, aliases=("ifsc", "ifsc_code")),
        ),
    )


def receipt_schema() -> DocumentSchema:
    """Schema for point-of-sale receipts."""
    return DocumentSchema(
        name="receipt",
        description="Point-of-sale receipt for a completed payment",
        fields=(
            FieldSpec("merchant_name", FieldType.STRING, required=True,
                      aliases=("merchant", "store", "shop", "vendor", "seller", "store_name")),
            FieldSpec("receipt_number", FieldType.STRING,
                      aliases=("receipt_no", "receipt_id", "bill_no", "txn_id", "transaction_id")),
            FieldSpec("receipt_date", FieldType.DATE, required=True,
                      aliases=("date", "transaction_date", "purchase_date", "date_time")),
            FieldSpec("time_of_day", FieldType.STRING, aliases=("time", "transaction_time")),
            FieldSpec("total_amount", FieldType.MONEY, required=True,
                      aliases=("total", "amount", "grand_total", "amount_paid")),
            FieldSpec("tax_amount", FieldType.MONEY, aliases=("tax", "vat", "gst")),
            FieldSpec("payment_method", FieldType.ENUM, choices=PAYMENT_METHOD_CHOICES,
                      aliases=("payment", "paid_by", "tender", "payment_mode")),
            _currency_field(),
            FieldSpec("cashier", FieldType.STRING, aliases=("served_by", "cashier_name")),
        ),
    )


def contract_schema() -> DocumentSchema:
    """Schema for agreements between two or more parties."""
    return DocumentSchema(
        name="contract",
        description="Legal agreement between named parties",
        fields=(
            FieldSpec("title", FieldType.STRING, required=True,
                      aliases=("agreement_title", "subject", "contract_title")),
            FieldSpec("party_a", FieldType.STRING, required=True,
                      aliases=("party_one", "first_party", "lessor", "employer", "licensor", "party1")),
            FieldSpec("party_b", FieldType.STRING, required=True,
                      aliases=("party_two", "second_party", "lessee", "employee", "licensee", "party2")),
            FieldSpec("effective_date", FieldType.DATE, required=True,
                      aliases=("start_date", "commencement_date", "agreement_date", "dated", "effective_from")),
            FieldSpec("end_date", FieldType.DATE,
                      aliases=("expiry_date", "termination_date", "expires_on", "valid_until")),
            FieldSpec("governing_law", FieldType.STRING, aliases=("jurisdiction", "governed_by", "law")),
            FieldSpec("contract_value", FieldType.MONEY,
                      aliases=("value", "consideration", "fee", "contract_amount", "total_value")),
            FieldSpec("notice_period_days", FieldType.NUMBER,
                      aliases=("notice_period", "termination_notice", "notice_days")),
        ),
    )


def bank_statement_schema() -> DocumentSchema:
    """Schema for bank and card account statements."""
    return DocumentSchema(
        name="bank_statement",
        description="Periodic account statement with opening and closing balances",
        fields=(
            FieldSpec("account_holder", FieldType.STRING, required=True,
                      aliases=("customer_name", "name", "account_name", "holder", "account_holder_name")),
            FieldSpec("account_number", FieldType.STRING, required=True,
                      aliases=("acct_no", "account_no", "a_c_no", "account", "account_num")),
            FieldSpec("bank_name", FieldType.STRING, aliases=("bank", "institution")),
            FieldSpec("ifsc_code", FieldType.STRING, aliases=("ifsc",)),
            FieldSpec("statement_start", FieldType.DATE, required=True,
                      aliases=("period_start", "from_date", "start_date", "from")),
            FieldSpec("statement_end", FieldType.DATE, required=True,
                      aliases=("period_end", "to_date", "end_date", "to")),
            FieldSpec("opening_balance", FieldType.MONEY, required=True,
                      aliases=("opening", "opening_bal", "start_balance", "balance_brought_forward")),
            FieldSpec("closing_balance", FieldType.MONEY, required=True,
                      aliases=("closing", "closing_bal", "end_balance", "ending_balance")),
            FieldSpec("total_debits", FieldType.MONEY, aliases=("debits", "total_debit", "withdrawals")),
            FieldSpec("total_credits", FieldType.MONEY, aliases=("credits", "total_credit", "deposits")),
            _currency_field(),
            FieldSpec("account_type", FieldType.ENUM, choices=ACCOUNT_TYPE_CHOICES,
                      aliases=("type_of_account", "acct_type")),
        ),
    )


def resume_schema() -> DocumentSchema:
    """Schema for CVs and resumes."""
    return DocumentSchema(
        name="resume",
        description="Curriculum vitae of a job candidate",
        fields=(
            FieldSpec("candidate_name", FieldType.STRING, required=True,
                      aliases=("name", "full_name", "applicant", "applicant_name", "candidate")),
            FieldSpec("email", FieldType.EMAIL, aliases=("email_address", "e_mail", "mail")),
            FieldSpec("phone", FieldType.PHONE, aliases=("mobile", "contact", "phone_number", "contact_number")),
            FieldSpec("location", FieldType.STRING, aliases=("address", "city", "current_location")),
            FieldSpec("headline", FieldType.STRING,
                      aliases=("title", "job_title", "position_title", "designation")),
            FieldSpec("total_experience_years", FieldType.NUMBER,
                      aliases=("years_of_experience", "experience_years", "experience")),
            FieldSpec("highest_qualification", FieldType.STRING,
                      aliases=("education", "qualification", "degree")),
            FieldSpec("skills", FieldType.STRING, aliases=("key_skills", "skill_set", "technical_skills")),
            FieldSpec("linkedin_url", FieldType.STRING, aliases=("linkedin", "linkedin_profile")),
        ),
    )


def purchase_order_schema() -> DocumentSchema:
    """Schema for purchase orders issued by a buyer."""
    return DocumentSchema(
        name="purchase_order",
        description="Order issued by a buyer to a supplier",
        fields=(
            FieldSpec("po_number", FieldType.STRING, required=True,
                      aliases=("po_no", "purchase_order_number", "order_number", "order_no", "po_id")),
            FieldSpec("po_date", FieldType.DATE, required=True,
                      aliases=("order_date", "date", "issued_on")),
            FieldSpec("buyer_name", FieldType.STRING, required=True,
                      aliases=("buyer", "company", "requested_by", "customer")),
            FieldSpec("supplier_name", FieldType.STRING, required=True,
                      aliases=("vendor", "vendor_name", "seller", "supplier")),
            FieldSpec("delivery_date", FieldType.DATE,
                      aliases=("expected_delivery", "delivery_by", "required_by")),
            FieldSpec("ship_to", FieldType.STRING,
                      aliases=("delivery_address", "shipping_address", "deliver_to")),
            _currency_field(),
            FieldSpec("subtotal", FieldType.MONEY, aliases=("sub_total", "items_total")),
            FieldSpec("tax_amount", FieldType.MONEY, aliases=("tax", "gst")),
            FieldSpec("total_amount", FieldType.MONEY, required=True,
                      aliases=("total", "grand_total", "order_total", "po_total")),
            FieldSpec("payment_terms", FieldType.STRING, aliases=("terms", "payment_term")),
        ),
    )


def id_document_schema() -> DocumentSchema:
    """Schema for government-issued identity documents."""
    return DocumentSchema(
        name="id_document",
        description="Government identity document such as a passport or licence",
        fields=(
            FieldSpec("document_type", FieldType.ENUM, required=True, choices=ID_DOCUMENT_TYPE_CHOICES,
                      aliases=("type", "id_type", "doc_type")),
            FieldSpec("full_name", FieldType.STRING, required=True,
                      aliases=("name", "holder_name", "given_names", "surname_and_given_names")),
            FieldSpec("date_of_birth", FieldType.DATE, required=True,
                      aliases=("dob", "birth_date", "born_on")),
            FieldSpec("document_number", FieldType.STRING, required=True,
                      aliases=("id_number", "number", "doc_number", "document_no", "id_no")),
            FieldSpec("issue_date", FieldType.DATE, aliases=("date_of_issue", "issued_on", "issued")),
            FieldSpec("expiry_date", FieldType.DATE,
                      aliases=("valid_until", "date_of_expiry", "expires_on", "expiry")),
            FieldSpec("issuing_authority", FieldType.STRING, aliases=("issued_by", "authority", "issuer")),
            FieldSpec("nationality", FieldType.STRING, aliases=("country", "citizenship")),
            FieldSpec("gender", FieldType.ENUM, choices=GENDER_CHOICES, aliases=("sex",)),
            FieldSpec("pan_number", FieldType.STRING, aliases=("pan",)),
            FieldSpec("card_number", FieldType.STRING, aliases=("card_no",)),
        ),
    )


def report_schema() -> DocumentSchema:
    """Schema for analytical and business reports."""
    return DocumentSchema(
        name="report",
        description="Analytical or business report with a summary",
        fields=(
            FieldSpec("title", FieldType.STRING, required=True,
                      aliases=("report_title", "subject", "heading")),
            FieldSpec("author", FieldType.STRING, aliases=("prepared_by", "written_by", "authors")),
            FieldSpec("report_date", FieldType.DATE, aliases=("date", "published", "published_on")),
            FieldSpec("organization", FieldType.STRING,
                      aliases=("company", "department", "issuer", "organisation")),
            FieldSpec("summary", FieldType.STRING, aliases=("abstract", "executive_summary", "overview")),
            FieldSpec("reporting_period", FieldType.STRING, aliases=("period", "period_covered")),
        ),
    )


BUILTIN_SCHEMA_FACTORIES = (
    invoice_schema,
    receipt_schema,
    contract_schema,
    bank_statement_schema,
    resume_schema,
    purchase_order_schema,
    id_document_schema,
    report_schema,
)


def build_builtin_registry() -> SchemaRegistry:
    """Return a new registry populated with every built-in schema."""
    registry = SchemaRegistry()
    for factory in BUILTIN_SCHEMA_FACTORIES:
        registry.register(factory())
    logger.debug("built builtin registry with %d schemas", len(registry))
    return registry


__all__ = [
    "ACCOUNT_TYPE_CHOICES",
    "BUILTIN_SCHEMA_FACTORIES",
    "CURRENCY_CHOICES",
    "GENDER_CHOICES",
    "ID_DOCUMENT_TYPE_CHOICES",
    "PAYMENT_METHOD_CHOICES",
    "bank_statement_schema",
    "build_builtin_registry",
    "contract_schema",
    "id_document_schema",
    "invoice_schema",
    "normalize_currency",
    "purchase_order_schema",
    "receipt_schema",
    "report_schema",
    "resume_schema",
]
