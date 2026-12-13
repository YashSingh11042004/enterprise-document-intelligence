import os
import shutil
import uuid
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from extractors.json_extractor import (
    extract_structured_anthropic,
    extract_structured_bedrock,
    extract_structured_local,
)
from extractors.pdf_extractor import extract_text_from_pdf
from models.schemas import HealthResponse, StructuredExtractionResult, TextExtractionResult

load_dotenv()

UPLOAD_DIR = Path(os.environ.get("UPLOAD_DIR", "uploads"))
UPLOAD_DIR.mkdir(exist_ok=True)
MAX_SIZE = int(os.environ.get("MAX_UPLOAD_SIZE_MB", 50)) * 1024 * 1024

app = FastAPI(title="Enterprise Document Intelligence", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

frontend_path = Path(__file__).parent.parent / "frontend"
if frontend_path.exists():
    app.mount("/app", StaticFiles(directory=str(frontend_path), html=True), name="frontend")


@app.get("/", include_in_schema=False)
async def root():
    return {"message": "Enterprise Document Intelligence API", "docs": "/docs"}


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok",
        version="1.0.0",
        features={
            "pdf_extraction": True,
            "anthropic_ai": bool(os.environ.get("ANTHROPIC_API_KEY")),
            "aws_bedrock": bool(os.environ.get("AWS_ACCESS_KEY_ID")),
            "local_mode": True,
        },
    )


@app.post("/extract/text", response_model=TextExtractionResult)
async def extract_text(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    tmp_path = UPLOAD_DIR / f"{uuid.uuid4()}.pdf"
    try:
        content = await file.read()
        if len(content) > MAX_SIZE:
            raise HTTPException(status_code=413, detail="File too large")
        tmp_path.write_bytes(content)
        result = extract_text_from_pdf(str(tmp_path))
    finally:
        tmp_path.unlink(missing_ok=True)

    return TextExtractionResult(
        filename=file.filename,
        page_count=result["page_count"],
        text=result["text"],
        metadata=result["metadata"],
    )


@app.post("/extract/structured", response_model=StructuredExtractionResult)
async def extract_structured(
    file: UploadFile = File(...),
    mode: Optional[str] = Form("auto"),
    custom_prompt: Optional[str] = Form(None),
):
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    tmp_path = UPLOAD_DIR / f"{uuid.uuid4()}.pdf"
    try:
        content = await file.read()
        if len(content) > MAX_SIZE:
            raise HTTPException(status_code=413, detail="File too large")
        tmp_path.write_bytes(content)
        pdf_data = extract_text_from_pdf(str(tmp_path))
    finally:
        tmp_path.unlink(missing_ok=True)

    text = pdf_data["text"]

    try:
        if mode == "bedrock" and os.environ.get("AWS_ACCESS_KEY_ID"):
            data, model = extract_structured_bedrock(text)
        elif (mode in ("auto", "anthropic")) and os.environ.get("ANTHROPIC_API_KEY"):
            data, model = extract_structured_anthropic(text, custom_prompt=custom_prompt)
        else:
            data = extract_structured_local(text)
            model = "local-rule-based"
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Extraction failed: {exc}") from exc

    return StructuredExtractionResult(
        filename=file.filename,
        extracted_data=data,
        raw_text=text[:2000],
        model_used=model,
    )
