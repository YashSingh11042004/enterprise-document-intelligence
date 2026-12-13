"""Document processing service — orchestrates extraction pipeline."""
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from sqlalchemy.orm import Session

from config import get_settings
from database import crud
from database.models import ProcessingStatus
from extractors.json_extractor import (
    extract_structured_anthropic,
    extract_structured_bedrock,
    extract_structured_local,
)
from extractors.keyword_extractor import compute_text_stats, extract_entities, extract_keywords
from extractors.pdf_extractor import extract_text_from_pdf
from extractors.table_extractor import extract_tables_from_pdf, tables_to_markdown


settings = get_settings()


def process_text_extraction(
    db: Session,
    file_path: str,
    original_filename: str,
    file_size: int,
) -> dict[str, Any]:
    t0 = time.monotonic()
    doc = crud.create_document(db, str(uuid.uuid4()), original_filename, file_size)
    job = crud.create_job(db, doc.id, original_filename, "text")

    try:
        result = extract_text_from_pdf(file_path)
        stats = compute_text_stats(result["text"])
        entities = extract_entities(result["text"])
        keywords = extract_keywords(result["text"], top_n=15)

        crud.update_document(
            db, doc.id,
            page_count=result["page_count"],
            status=ProcessingStatus.completed,
            doc_metadata={**result["metadata"], "stats": stats},
        )
        elapsed = round((time.monotonic() - t0) * 1000, 2)
        crud.complete_job(
            db, job.id,
            model_used="pdfplumber",
            result_text=result["text"][:5000],
            processing_time_ms=elapsed,
        )
        return {
            "document_id": doc.id,
            "job_id": job.id,
            "filename": original_filename,
            "page_count": result["page_count"],
            "text": result["text"],
            "metadata": result["metadata"],
            "stats": stats,
            "entities": entities,
            "keywords": keywords,
            "processing_time_ms": elapsed,
        }
    except Exception as exc:
        crud.update_document(db, doc.id, status=ProcessingStatus.failed, error_message=str(exc))
        crud.complete_job(db, job.id, error_message=str(exc))
        raise


def process_structured_extraction(
    db: Session,
    file_path: str,
    original_filename: str,
    file_size: int,
    mode: str = "auto",
    schema: Optional[dict] = None,
    custom_prompt: Optional[str] = None,
) -> dict[str, Any]:
    t0 = time.monotonic()
    doc = crud.create_document(db, str(uuid.uuid4()), original_filename, file_size)
    job = crud.create_job(db, doc.id, original_filename, "structured", mode=mode, custom_prompt=custom_prompt)

    try:
        pdf_data = extract_text_from_pdf(file_path)
        text = pdf_data["text"]

        if mode == "bedrock" and settings.aws_access_key_id:
            data, model = extract_structured_bedrock(text, schema)
        elif (mode in ("auto", "anthropic")) and settings.anthropic_api_key:
            data, model = extract_structured_anthropic(text, schema, custom_prompt)
        else:
            data = extract_structured_local(text, schema)
            model = "local-rule-based"

        crud.update_document(
            db, doc.id,
            page_count=pdf_data["page_count"],
            status=ProcessingStatus.completed,
            doc_metadata=pdf_data["metadata"],
        )
        elapsed = round((time.monotonic() - t0) * 1000, 2)
        crud.complete_job(
            db, job.id,
            model_used=model,
            result_json=data,
            processing_time_ms=elapsed,
        )
        return {
            "document_id": doc.id,
            "job_id": job.id,
            "filename": original_filename,
            "extracted_data": data,
            "raw_text": text[:2000],
            "model_used": model,
            "processing_time_ms": elapsed,
        }
    except Exception as exc:
        crud.update_document(db, doc.id, status=ProcessingStatus.failed, error_message=str(exc))
        crud.complete_job(db, job.id, error_message=str(exc))
        raise


def process_table_extraction(
    db: Session,
    file_path: str,
    original_filename: str,
    file_size: int,
    output_format: str = "json",
) -> dict[str, Any]:
    t0 = time.monotonic()
    doc = crud.create_document(db, str(uuid.uuid4()), original_filename, file_size)
    job = crud.create_job(db, doc.id, original_filename, "table")

    try:
        result = extract_tables_from_pdf(file_path)
        output = result["tables"]
        if output_format == "markdown":
            output = tables_to_markdown(result["tables"])

        elapsed = round((time.monotonic() - t0) * 1000, 2)
        crud.update_document(db, doc.id, status=ProcessingStatus.completed)
        crud.complete_job(
            db, job.id,
            model_used="pdfplumber-tables",
            result_json={"table_count": result["table_count"], "tables": result["tables"]},
            processing_time_ms=elapsed,
        )
        return {
            "document_id": doc.id,
            "job_id": job.id,
            "filename": original_filename,
            "table_count": result["table_count"],
            "tables": output,
            "processing_time_ms": elapsed,
        }
    except Exception as exc:
        crud.update_document(db, doc.id, status=ProcessingStatus.failed, error_message=str(exc))
        crud.complete_job(db, job.id, error_message=str(exc))
        raise
