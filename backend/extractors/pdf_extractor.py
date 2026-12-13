import pdfplumber
from pathlib import Path
from typing import Any


def extract_text_from_pdf(file_path: str) -> dict[str, Any]:
    path = Path(file_path)
    pages_text = []
    metadata = {}

    with pdfplumber.open(path) as pdf:
        metadata = {
            "title": pdf.metadata.get("Title", ""),
            "author": pdf.metadata.get("Author", ""),
            "subject": pdf.metadata.get("Subject", ""),
            "creator": pdf.metadata.get("Creator", ""),
            "page_count": len(pdf.pages),
        }
        for page in pdf.pages:
            text = page.extract_text() or ""
            pages_text.append(text)

    full_text = "\n\n".join(pages_text)
    return {
        "text": full_text,
        "page_count": len(pages_text),
        "metadata": metadata,
        "pages": pages_text,
    }
