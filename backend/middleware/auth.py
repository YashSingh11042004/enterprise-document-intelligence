"""Optional API key authentication."""
from fastapi import HTTPException, Security, status
from fastapi.security import APIKeyHeader

from config import get_settings

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def verify_api_key(api_key: str | None = Security(_api_key_header)) -> str | None:
    settings = get_settings()
    if not settings.api_keys:
        return None  # Auth disabled
    if not api_key or api_key not in settings.api_keys:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    return api_key
