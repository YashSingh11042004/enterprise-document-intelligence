from pydantic import BaseModel
from typing import Any, Optional


class ExtractionRequest(BaseModel):
    extraction_schema: Optional[dict[str, Any]] = None
    custom_prompt: Optional[str] = None


class TextExtractionResult(BaseModel):
    filename: str
    page_count: int
    text: str
    metadata: dict[str, Any]


class StructuredExtractionResult(BaseModel):
    filename: str
    extracted_data: dict[str, Any]
    raw_text: str
    model_used: str


class HealthResponse(BaseModel):
    status: str
    version: str
    features: dict[str, bool]
