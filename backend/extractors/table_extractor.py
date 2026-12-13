"""Extract tables from PDFs as structured data."""
from pathlib import Path
from typing import Any
import pdfplumber


def extract_tables_from_pdf(file_path: str) -> dict[str, Any]:
    path = Path(file_path)
    all_tables: list[dict[str, Any]] = []
    table_count = 0

    with pdfplumber.open(path) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            tables = page.extract_tables()
            for tbl_idx, table in enumerate(tables):
                if not table:
                    continue
                table_count += 1
                headers = [str(cell or "").strip() for cell in table[0]] if table else []
                rows = []
                for row in table[1:]:
                    if any(cell for cell in row):
                        rows.append([str(cell or "").strip() for cell in row])
                all_tables.append({
                    "table_index": table_count,
                    "page": page_num,
                    "headers": headers,
                    "rows": rows,
                    "row_count": len(rows),
                    "col_count": len(headers),
                })

    return {
        "table_count": len(all_tables),
        "tables": all_tables,
    }


def tables_to_markdown(tables: list[dict[str, Any]]) -> str:
    parts = []
    for tbl in tables:
        parts.append(f"\n**Table {tbl['table_index']} (Page {tbl['page']})**\n")
        headers = tbl.get("headers", [])
        rows = tbl.get("rows", [])
        if headers:
            parts.append("| " + " | ".join(headers) + " |")
            parts.append("| " + " | ".join(["---"] * len(headers)) + " |")
        for row in rows:
            parts.append("| " + " | ".join(row) + " |")
    return "\n".join(parts)
