# Enterprise Document Intelligence

Extract text and structured JSON data from PDF documents using AI or local rule-based processing.

## Features

- **PDF Text Extraction** — extract raw text from any PDF, page by page
- **Structured JSON Extraction** — AI-powered or local rule-based extraction of key fields
- **Multiple AI backends** — Anthropic Claude API, AWS Bedrock, or offline local mode
- **Professional web UI** — drag-and-drop upload, dark theme, real-time results
- **REST API** — FastAPI with OpenAPI docs at `/docs`

## Quick Start

```bash
cd backend
pip install -r requirements.txt
cp ../.env.example ../.env   # then fill in your keys (optional)
uvicorn main:app --reload
```

Open http://localhost:8000/app for the UI, or http://localhost:8000/docs for the API.

## Extraction Modes

| Mode | Requires | Description |
|------|----------|-------------|
| `auto` | Nothing | Uses best available (AI if key set, else local) |
| `anthropic` | `ANTHROPIC_API_KEY` | Claude Sonnet via Anthropic API |
| `bedrock` | AWS credentials | Claude via AWS Bedrock |
| `local` | Nothing | Rule-based extraction, works offline |

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | System status and feature availability |
| POST | `/extract/text` | Extract raw text from PDF |
| POST | `/extract/structured` | Extract structured JSON from PDF |

## Project Structure

```
enterprise-document-intelligence/
├── backend/
│   ├── main.py              # FastAPI app
│   ├── requirements.txt
│   ├── extractors/
│   │   ├── pdf_extractor.py # PDF text extraction
│   │   └── json_extractor.py# AI & local JSON extraction
│   └── models/
│       └── schemas.py       # Pydantic models
├── frontend/
│   └── index.html           # Single-page web UI
├── tests/
│   └── test_api.py
├── .env.example
└── .gitignore
```

## Running Tests

```bash
cd backend
pip install -r requirements.txt
pytest ../tests/
```

## Environment Variables

See `.env.example` for all available configuration options.
