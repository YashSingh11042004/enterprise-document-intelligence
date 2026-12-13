# Enterprise Document Intelligence

[![CI](https://github.com/YashSingh11042004/enterprise-document-intelligence/actions/workflows/ci.yml/badge.svg)](https://github.com/YashSingh11042004/enterprise-document-intelligence/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Claude](https://img.shields.io/badge/Claude-D97757?logo=anthropic&logoColor=white)
![AWS Bedrock](https://img.shields.io/badge/AWS%20Bedrock-FF9900?logo=amazonaws&logoColor=white)

Extract text, tables and **structured JSON** from PDF documents using Claude (Anthropic API or AWS Bedrock) — or fully offline with rule-based processing.

## Features
- **PDF text extraction** — raw text, page by page
- **Structured extraction** — AI-powered or local rule-based extraction of key fields
- **Multiple backends** — Anthropic API, AWS Bedrock, or offline local mode with automatic selection
- **Table and keyword extractors**
- **Auth middleware and structured request logging**
- **REST API** with OpenAPI docs at `/docs`, plus a drag-and-drop web UI

## Architecture
```mermaid
flowchart LR
    PDF[PDF upload] --> API[FastAPI]
    API --> PX[PDF extractor]
    PX --> M{Mode}
    M -->|anthropic| CL[Claude API]
    M -->|bedrock| BR[AWS Bedrock]
    M -->|local| RB[Rule-based extractor]
    CL --> J[Structured JSON]
    BR --> J
    RB --> J
```

## Extraction modes
| Mode | Requires | Description |
|------|----------|-------------|
| `auto` | Nothing | Best available (AI if a key is set, otherwise local) |
| `anthropic` | `ANTHROPIC_API_KEY` | Claude via the Anthropic API |
| `bedrock` | AWS credentials | Claude via AWS Bedrock |
| `local` | Nothing | Rule-based extraction, works offline |

## Polyglot components
| Component | Language | Purpose |
|---|---|---|
| `backend/` | Python (FastAPI) | Extraction pipeline and REST API |
| `go/healthcheck/` | Go | Health-monitor daemon that exits non-zero after repeated failures |
| `rust/text_processor/` | Rust | Text statistics, keyword, entity and document-type classification CLI |

## Quick start
```bash
cd backend
pip install -r requirements.txt
cp ../.env.example ../.env   # optional: add keys
uvicorn main:app --reload
```
UI at http://localhost:8000/app, API docs at http://localhost:8000/docs.

## API
| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | System status and feature availability |
| POST | `/extract/text` | Extract raw text from a PDF |
| POST | `/extract/structured` | Extract structured JSON from a PDF |

## Tests
```bash
pip install -r backend/requirements.txt
pytest -q tests
```

## Roadmap
- [ ] OCR for scanned documents
- [ ] Schema-driven extraction (user-supplied JSON schema)
- [ ] Extraction accuracy benchmarks per mode

## License
[MIT](LICENSE)
