"""
Enterprise Document Intelligence — FastAPI application entry point.
"""
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from config import get_settings
from database.session import init_db
from middleware.logging_middleware import LoggingMiddleware
from routers import documents, extraction, health

settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "Enterprise-grade PDF document intelligence platform. "
        "Extract text, structured JSON, tables, keywords, and entities "
        "from PDF documents using AI or offline local processing."
    ),
    contact={"name": "Enterprise Document Intelligence", "email": "admin@example.com"},
    license_info={"name": "MIT"},
    openapi_tags=[
        {"name": "Health", "description": "System health and usage statistics"},
        {"name": "Extraction", "description": "PDF extraction endpoints (text, JSON, tables, keywords)"},
        {"name": "Documents", "description": "Document history and job management"},
    ],
)

# Middleware
app.add_middleware(LoggingMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Routers
app.include_router(health.router)
app.include_router(extraction.router)
app.include_router(documents.router)

# Static frontend
frontend_path = Path(__file__).parent.parent / "frontend"
if frontend_path.exists():
    app.mount("/app", StaticFiles(directory=str(frontend_path), html=True), name="frontend")


@app.on_event("startup")
async def startup_event():
    init_db()
