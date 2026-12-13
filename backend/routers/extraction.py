"""Extraction endpoints — text, structured JSON, tables, keywords."""
import uuid
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from config import get_settings
from database.session import get_db
from middleware.auth import verify_api_key
from services.document_service import (
    process_structured_extraction,
    process_table_extraction,
    process_text_extraction,
)

router = APIRouter(prefix="/extract", tags=["Extraction"])
settings = get_settings()


async def _save_temp(file: UploadFile) -> tuple[Path, int]:
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    content = await file.read()
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail=f"File exceeds {settings.max_upload_size_mb}MB limit")
    tmp = settings.upload_path / f"{uuid.uuid4()}.pdf"
    tmp.write_bytes(content)
    return tmp, len(content)


@router.post("/text")
async def extract_text(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    _: str | None = Depends(verify_api_key),
):
    tmp, size = await _save_temp(file)
    try:
        return process_text_extraction(db, str(tmp), file.filename, size)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        tmp.unlink(missing_ok=True)


@router.post("/structured")
async def extract_structured(
    file: UploadFile = File(...),
    mode: Optional[str] = Form("auto"),
    custom_prompt: Optional[str] = Form(None),
    db: Session = Depends(get_db),
    _: str | None = Depends(verify_api_key),
):
    tmp, size = await _save_temp(file)
    try:
        return process_structured_extraction(
            db, str(tmp), file.filename, size,
            mode=mode or "auto",
            custom_prompt=custom_prompt,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        tmp.unlink(missing_ok=True)


@router.post("/tables")
async def extract_tables(
    file: UploadFile = File(...),
    output_format: Optional[str] = Form("json"),
    db: Session = Depends(get_db),
    _: str | None = Depends(verify_api_key),
):
    """Extract tables from PDF. output_format: 'json' or 'markdown'."""
    tmp, size = await _save_temp(file)
    try:
        return process_table_extraction(
            db, str(tmp), file.filename, size,
            output_format=output_format or "json",
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        tmp.unlink(missing_ok=True)


@router.post("/keywords")
async def extract_keywords_endpoint(
    file: UploadFile = File(...),
    top_n: int = Form(20),
    _: str | None = Depends(verify_api_key),
):
    """Extract keywords, entities, and text statistics from PDF."""
    from extractors.pdf_extractor import extract_text_from_pdf
    from extractors.keyword_extractor import extract_keywords, extract_entities, compute_text_stats
    import uuid as _uuid

    tmp, _ = await _save_temp(file)
    try:
        pdf = extract_text_from_pdf(str(tmp))
        text = pdf["text"]
        return {
            "filename": file.filename,
            "page_count": pdf["page_count"],
            "keywords": extract_keywords(text, top_n=top_n),
            "entities": extract_entities(text),
            "stats": compute_text_stats(text),
        }
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        tmp.unlink(missing_ok=True)
