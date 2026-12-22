"""A small hand-written labelled corpus used to bootstrap the document classifier.

Each label has five short, realistic snippets. The texts are deliberately varied in
wording and layout (OCR-style line breaks, currency symbols, table headers) so the
model does not learn a single template. They are intended for bootstrapping and for
tests; a production deployment should train on its own labelled documents.
"""
from __future__ import annotations

from collections.abc import Iterator

SEED_CORPUS: dict[str, tuple[str, ...]] = {
    "invoice": (
        "TAX INVOICE\nInvoice No: INV-2024-0147\nBill To: Acme Traders Pvt Ltd\n"
        "Item  Qty  Rate  Amount\nConsulting services  10  1500.00  15000.00\n"
        "Subtotal 15000.00  GST 18% 2700.00  Amount due INR 17700.00  Due date 30/04/2024",
        "Invoice Number 88213. Issued on 2024-02-10 to Northwind Stores. Please pay the "
        "amount due within 30 days. Subtotal USD 4,200.00, tax USD 336.00, total USD 4,536.00. "
        "Remit payment by bank transfer quoting the invoice number.",
        "Invoice #A-1029\nFrom: Blue Harbor Logistics\nBill to: Kestrel Foods\n"
        "Freight charges 780.00\nHandling fee 45.00\nVAT 20% 165.00\nTotal payable 990.00 EUR\n"
        "Payment terms: net 15",
        "Tax invoice for monthly maintenance contract. Quantity 3 units at unit price 220.00. "
        "Subtotal 660.00. Amount due 660.00 GBP. Due date 14 June 2024. Thank you for your business.",
        "INVOICE\nInvoice Date: 03 Jan 2024\nSeller GSTIN 29ABCDE1234F1Z5\nBuyer: Riverside Clinic\n"
        "Line items: 12 cartons of gloves, 4 boxes of masks.\nGrand total 5,640.50 INR after tax.",
    ),
    "receipt": (
        "SUPERMART EXPRESS\nReceipt 00442  Cashier: Priya\nMilk 2 x 28.00\nBread 1 x 35.00\n"
        "Total 91.00\nCash tendered 100.00\nChange due 9.00\nThank you for shopping with us",
        "Payment received. Paid by card ending 4421. Amount 62.50 USD. Merchant: Bean and Leaf Cafe. "
        "Receipt number R-7781. Thank you for your purchase.",
        "Cafe Aroma receipt. 2 espresso 6.40, 1 croissant 3.20. Sub total 9.60. Tip 1.00. "
        "Paid in cash. Keep this receipt for returns within 7 days.",
        "Fuel station receipt. Pump 4, 32.5 litres unleaded at 102.40 per litre, total 3328.00 INR. "
        "Paid by UPI. Transaction reference 90321 recorded.",
        "Pharmacy till receipt\nParacetamol 500mg  2  18.00\nCough syrup  1  95.00\nTotal 131.00\n"
        "Payment mode: card\nThis is not a tax invoice. Goods once sold cannot be returned.",
    ),
    "contract": (
        "This Agreement is entered into between the Party of the First Part and the Party of the "
        "Second Part. The parties agree to the terms set out herein. This Agreement is governed by "
        "the laws of the State of New York.",
        "Termination. Either party may terminate this agreement with thirty days written notice. "
        "The Consultant shall indemnify the Client against third party claims arising from negligence. "
        "Confidentiality obligations survive termination.",
        "WHEREAS the Licensor owns certain software; and WHEREAS the Licensee wishes to use it; "
        "NOW THEREFORE the parties agree as follows. The Licensee shall pay the license fee on signing.",
        "Employment Agreement between the Employer and the Employee. The Employee agrees to devote "
        "full working time to the duties described in Schedule A. Non-compete obligations apply for "
        "twelve months after the effective date.",
        "Lease agreement. The Tenant shall pay rent monthly in advance. The Landlord shall maintain "
        "the premises. Governing law and jurisdiction shall be the courts of Delhi. Signed by both "
        "parties hereinafter referred to as the Lessor and the Lessee.",
    ),
    "bank_statement": (
        "ACCOUNT STATEMENT\nAccount Number ending 7731\nStatement period 01 Mar 2024 to 31 Mar 2024\n"
        "Opening balance 52,310.45\nDate Description Debit Credit Balance\n"
        "Closing balance 48,902.10",
        "Transaction history for your savings account. Date, narrative, debit, credit and running "
        "balance are shown for each entry. Interest credit of 112.30 posted on 31 March.",
        "Bank statement. Account holder: R. Mehta. Opening balance 10,000.00. Total credits 25,500.00. "
        "Total debits 18,250.75. Closing balance 17,249.25. IFSC ICIC0001234.",
        "Monthly statement of your current account. Each line shows the transaction date, "
        "the description of the transaction, debit or credit amount and the closing balance "
        "after the transaction.",
        "Credit card statement summary: statement period ending 15 Feb 2024, previous balance, "
        "payments received, new transactions and minimum amount due. Available credit limit shown on "
        "the second page.",
    ),
    "resume": (
        "Priya Raman\nSenior Software Engineer\nEmail priya.raman@example.com  Phone +91 98765 43210\n"
        "Experience\n2018-2024 Backend Engineer at Lumen Labs\nSkills Python, FastAPI, PostgreSQL\n"
        "Education B.Tech Computer Science",
        "Curriculum vitae of Daniel Ortiz. Objective: a data analyst role using SQL and Python. "
        "Work experience includes five years in reporting. Certifications and hobbies listed below. "
        "References available on request.",
        "Profile: marketing manager with eight years of experience. Education: MBA in marketing. "
        "Skills include campaign planning, SEO and analytics. LinkedIn profile linked in the header.",
        "Ahmed Khan. Languages: English, Urdu. Projects: built a churn model. Employment history "
        "spans three companies. Education and skills sections follow the experience section.",
        "Jane Doe - Registered nurse with 6 years of clinical experience in cardiology. Skills: "
        "patient care, triage, electronic records. Education: BSc Nursing.",
    ),
    "purchase_order": (
        "PURCHASE ORDER\nPO Number PO-55821\nBuyer: Harbor Manufacturing\nSupplier: Delta Steel Works\n"
        "Ship To: Plant 3, Pune\nRequested delivery date 15 May 2024\nTotal 88,400.00 INR",
        "Please supply the following items under this purchase order. Order quantity 500 pieces, "
        "unit price 12.40, delivery date 20 June. Payment terms net 45. Authorized by procurement.",
        "Purchase order number 7714 issued to Orion Packaging. Deliver to the warehouse dock by "
        "the required date. Items must match the approved quotation. Requested by Anil Sharma.",
        "PO No. 3390. Vendor: Greenfield Supplies. Ship to central store. Order total 1,250.00 USD "
        "including freight. Do not ship without a valid purchase order reference.",
        "Buyer requests the vendor to confirm this purchase order within two working days. Line items "
        "and delivery schedule are attached. Quantity, price and terms are binding once accepted.",
    ),
    "id_document": (
        "PASSPORT\nSurname: SINGH\nGiven names: ARJUN\nNationality: INDIAN\nDate of birth 12 Aug 1990\n"
        "Passport No. P1234567\nDate of expiry 11 Aug 2031\nPlace of issue New Delhi",
        "Driving licence. Holder name Maria Lopez. Date of birth 04 11 1988. Licence number "
        "DL-0420110012345. Valid until 2029. Issued by the transport authority. Blood group B+.",
        "Aadhaar card. Name and address of the holder. Year of birth and gender shown. "
        "This is a proof of identity and not a proof of citizenship.",
        "Identity card issued by the national registration office. Card number 4471 8820 1199. "
        "Holder nationality Canadian. Date of issue 2022-07-01. Sex F.",
        "Voter identity card of the elector. EPIC number ABC1234567. Name, father's name, "
        "age and gender of the elector are printed on the card with the constituency details.",
    ),
    "report": (
        "Annual Report 2023\nExecutive Summary\nRevenue grew by 12 percent year over year. This report "
        "summarises the key findings and recommendations for the board.",
        "Methodology. We surveyed 1,200 customers across four regions. The analysis uses regression "
        "models and the findings are presented in section three. Appendix A lists the data sources.",
        "Introduction. This technical report describes the performance evaluation of the new "
        "pipeline. Conclusion: throughput improved while latency stayed flat. Recommendations follow.",
        "Quarterly review prepared by the operations team. The findings indicate higher defect rates "
        "in the assembly line. Further analysis and a remediation plan are proposed in the appendix.",
        "Research report on urban mobility. Chapter one introduces the problem, chapter two covers "
        "methodology, and the conclusion summarises implications for city planners.",
    ),
}


def seed_labels() -> tuple[str, ...]:
    """Return the labels in the seed corpus, sorted alphabetically."""
    return tuple(sorted(SEED_CORPUS))


def iter_seed_examples() -> Iterator[tuple[str, str]]:
    """Yield ``(text, label)`` pairs in label order, then within-label order."""
    for label in seed_labels():
        for text in SEED_CORPUS[label]:
            yield text, label


def seed_training_data() -> tuple[list[str], list[str]]:
    """Return parallel lists ``(texts, labels)`` ready for model training."""
    texts: list[str] = []
    labels: list[str] = []
    for text, label in iter_seed_examples():
        texts.append(text)
        labels.append(label)
    return texts, labels


__all__ = ["SEED_CORPUS", "iter_seed_examples", "seed_labels", "seed_training_data"]
