import io
import pytest
from fastapi.testclient import TestClient

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'backend'))

from main import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert "features" in data


def test_extract_text_no_file():
    r = client.post("/extract/text")
    assert r.status_code == 422


def test_extract_text_wrong_type():
    r = client.post(
        "/extract/text",
        files={"file": ("test.txt", io.BytesIO(b"hello"), "text/plain")},
    )
    assert r.status_code == 400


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
