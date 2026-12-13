import json
import os
import re
from typing import Any, Optional


DEFAULT_SCHEMA = {
    "title": "string - document title if present",
    "date": "string - any dates mentioned",
    "author": "string - author or organization",
    "summary": "string - 2-3 sentence summary",
    "key_topics": "list of strings - main topics",
    "entities": "list of strings - named entities (people, orgs, places)",
    "document_type": "string - invoice/contract/report/letter/other",
}


def extract_structured_local(text: str, schema: Optional[dict] = None) -> dict[str, Any]:
    """Rule-based extraction when no API key is available."""
    result: dict[str, Any] = {}
    target = schema or DEFAULT_SCHEMA

    for key in target:
        result[key] = None

    lines = text.split("\n")
    if lines:
        result["title"] = lines[0].strip()[:200] or None

    date_pattern = r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\w+ \d{1,2},? \d{4})\b"
    dates = re.findall(date_pattern, text)
    result["date"] = dates[0] if dates else None

    words = text.split()
    result["summary"] = " ".join(words[:60]) + "..." if len(words) > 60 else text[:300]

    return result


def extract_structured_anthropic(
    text: str,
    schema: Optional[dict] = None,
    custom_prompt: Optional[str] = None,
) -> tuple[dict[str, Any], str]:
    import anthropic

    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    target_schema = schema or DEFAULT_SCHEMA
    schema_str = json.dumps(target_schema, indent=2)

    system = "You are a document intelligence assistant. Extract structured data from documents and return valid JSON only."

    if custom_prompt:
        user_msg = f"{custom_prompt}\n\nDocument text:\n{text[:8000]}"
    else:
        user_msg = (
            f"Extract the following fields from this document and return a JSON object.\n"
            f"Schema (field: description):\n{schema_str}\n\n"
            f"Document text:\n{text[:8000]}\n\n"
            f"Return only valid JSON, no explanation."
        )

    response = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=1024,
        messages=[{"role": "user", "content": user_msg}],
        system=system,
    )

    raw = response.content[0].text.strip()
    # Strip markdown code fences if present
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)

    return json.loads(raw), "claude-sonnet-4-6"


def extract_structured_bedrock(
    text: str,
    schema: Optional[dict] = None,
) -> tuple[dict[str, Any], str]:
    import boto3

    client = boto3.client(
        "bedrock-runtime",
        region_name=os.environ.get("AWS_REGION", "us-east-1"),
    )
    target_schema = schema or DEFAULT_SCHEMA
    schema_str = json.dumps(target_schema, indent=2)
    model_id = "anthropic.claude-3-sonnet-20240229-v1:0"

    body = json.dumps({
        "anthropic_version": "bedrock-2023-05-31",
        "max_tokens": 1024,
        "messages": [{
            "role": "user",
            "content": (
                f"Extract the following fields from this document and return a JSON object.\n"
                f"Schema:\n{schema_str}\n\n"
                f"Document:\n{text[:8000]}\n\n"
                f"Return only valid JSON."
            ),
        }],
    })

    resp = client.invoke_model(modelId=model_id, body=body)
    result = json.loads(resp["body"].read())
    raw = result["content"][0]["text"].strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    return json.loads(raw), f"bedrock:{model_id}"
