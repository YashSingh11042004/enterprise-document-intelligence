"""Comprehensive test suite for Enterprise Document Intelligence API."""
import io
import sys
import os

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

os.environ.setdefault("DATABASE_URL", "sqlite:///./test_doc_intelligence.db")
os.environ.setdefault("UPLOAD_DIR", "test_uploads")

from main import app
from database.session import get_db
from database.models import Base

# --- Test DB setup ---
TEST_DB_URL = "sqlite:///./test_doc_intelligence.db"
engine = create_engine(TEST_DB_URL, connect_args={"check_same_thread": False})
TestSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base.metadata.create_all(bind=engine)


def override_get_db():
    db = TestSession()
    try:
        yield db
    finally:
        db.close()


app.dependency_overrides[get_db] = override_get_db
client = TestClient(app)


# --- Health ---

def test_health_ok():
    r = client.get("/health")
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "ok"
    assert "version" in d
    assert "features" in d
    assert "usage" in d


def test_health_features():
    r = client.get("/health")
    features = r.json()["features"]
    assert features["pdf_extraction"] is True
    assert features["local_mode"] is True
    assert features["keyword_extraction"] is True


def test_root():
    r = client.get("/")
    assert r.status_code == 200
    assert "docs" in r.json()


def test_stats():
    r = client.get("/stats")
    assert r.status_code == 200
    d = r.json()
    assert "total_documents_processed" in d
    assert "total_extraction_jobs" in d


# --- Text Extraction ---

def test_extract_text_no_file():
    r = client.post("/extract/text")
    assert r.status_code == 422


def test_extract_text_wrong_type_txt():
    r = client.post(
        "/extract/text",
        files={"file": ("test.txt", io.BytesIO(b"hello world"), "text/plain")},
    )
    assert r.status_code == 400


def test_extract_text_wrong_type_docx():
    r = client.post(
        "/extract/text",
        files={"file": ("test.docx", io.BytesIO(b"PK\x03\x04"), "application/octet-stream")},
    )
    assert r.status_code == 400


def test_extract_text_empty_pdf_fails():
    r = client.post(
        "/extract/text",
        files={"file": ("test.pdf", io.BytesIO(b"not a real pdf"), "application/pdf")},
    )
    assert r.status_code in (400, 500)


# --- Structured Extraction ---

def test_extract_structured_no_file():
    r = client.post("/extract/structured")
    assert r.status_code == 422


def test_extract_structured_wrong_type():
    r = client.post(
        "/extract/structured",
        files={"file": ("test.txt", io.BytesIO(b"hello"), "text/plain")},
        data={"mode": "local"},
    )
    assert r.status_code == 400


def test_extract_structured_invalid_pdf():
    r = client.post(
        "/extract/structured",
        files={"file": ("test.pdf", io.BytesIO(b"garbage data"), "application/pdf")},
        data={"mode": "local"},
    )
    assert r.status_code in (400, 500)


# --- Table Extraction ---

def test_extract_tables_no_file():
    r = client.post("/extract/tables")
    assert r.status_code == 422


def test_extract_tables_wrong_type():
    r = client.post(
        "/extract/tables",
        files={"file": ("test.csv", io.BytesIO(b"a,b,c"), "text/csv")},
    )
    assert r.status_code == 400


# --- Keyword Extraction ---

def test_extract_keywords_no_file():
    r = client.post("/extract/keywords")
    assert r.status_code == 422


def test_extract_keywords_wrong_type():
    r = client.post(
        "/extract/keywords",
        files={"file": ("test.html", io.BytesIO(b"<html>hi</html>"), "text/html")},
    )
    assert r.status_code == 400


# --- Documents ---

def test_list_documents_empty():
    r = client.get("/documents")
    assert r.status_code == 200
    d = r.json()
    assert "total" in d
    assert "items" in d
    assert isinstance(d["items"], list)


def test_list_documents_pagination():
    r = client.get("/documents?skip=0&limit=5")
    assert r.status_code == 200
    d = r.json()
    assert d["limit"] == 5
    assert d["skip"] == 0


def test_get_document_not_found():
    r = client.get("/documents/99999")
    assert r.status_code == 404


def test_delete_document_not_found():
    r = client.delete("/documents/99999")
    assert r.status_code == 404


def test_list_jobs_not_found_document():
    r = client.get("/documents/99999/jobs")
    assert r.status_code == 404


def test_get_job_result_not_found():
    r = client.get("/documents/99999/jobs/1/result")
    assert r.status_code == 404


# --- Keyword extractor unit tests ---

def test_keyword_extractor():
    from extractors.keyword_extractor import extract_keywords, extract_entities, compute_text_stats
    text = "Machine learning and deep learning are transforming artificial intelligence research. John Smith at Google published new research in 2024."
    kws = extract_keywords(text, top_n=5)
    assert isinstance(kws, list)
    assert len(kws) > 0
    assert "keyword" in kws[0]
    assert "count" in kws[0]

    entities = extract_entities(text)
    assert "dates" in entities
    assert "proper_nouns" in entities

    stats = compute_text_stats(text)
    assert "word_count" in stats
    assert stats["word_count"] > 0
    assert "readability_score" in stats


def test_text_stats_empty():
    from extractors.keyword_extractor import compute_text_stats
    stats = compute_text_stats("")
    assert stats["word_count"] == 0


# Cleanup
def teardown_module(module):
    import shutil
    engine.dispose()
    import gc; gc.collect()
    import shutil
    shutil.rmtree("test_uploads", ignore_errors=True)
    try:
        import os
        os.remove("test_doc_intelligence.db")
    except (FileNotFoundError, PermissionError):
        pass
