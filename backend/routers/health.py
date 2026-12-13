"""Health and stats endpoints."""
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from config import get_settings
from database.crud import get_usage_stats
from database.session import get_db

router = APIRouter(tags=["Health"])
settings = get_settings()


@router.get("/health")
def health(db: Session = Depends(get_db)):
    stats = get_usage_stats(db)
    return {
        "status": "ok",
        "version": settings.app_version,
        "features": {
            "pdf_extraction": True,
            "table_extraction": settings.table_extraction_enabled,
            "keyword_extraction": True,
            "anthropic_ai": bool(settings.anthropic_api_key),
            "aws_bedrock": bool(settings.aws_access_key_id),
            "local_mode": True,
            "document_history": True,
        },
        "usage": stats,
    }


@router.get("/stats")
def stats(db: Session = Depends(get_db)):
    return get_usage_stats(db)


@router.get("/")
def root():
    return {
        "message": settings.app_name,
        "version": settings.app_version,
        "docs": "/docs",
        "ui": "/app",
    }
