from datetime import datetime, timezone
from sqlalchemy import JSON, Column, DateTime, Enum, Float, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase
import enum


class Base(DeclarativeBase):
    pass


class ExtractionMode(str, enum.Enum):
    auto = "auto"
    anthropic = "anthropic"
    bedrock = "bedrock"
    local = "local"


class ProcessingStatus(str, enum.Enum):
    pending = "pending"
    processing = "processing"
    completed = "completed"
    failed = "failed"


class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String(512), nullable=False, index=True)
    original_filename = Column(String(512), nullable=False)
    file_size_bytes = Column(Integer, nullable=False)
    page_count = Column(Integer, default=0)
    status = Column(Enum(ProcessingStatus), default=ProcessingStatus.pending)
    error_message = Column(Text, nullable=True)
    doc_metadata = Column(JSON, default=dict)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))


class ExtractionJob(Base):
    __tablename__ = "extraction_jobs"

    id = Column(Integer, primary_key=True, index=True)
    document_id = Column(Integer, nullable=False, index=True)
    filename = Column(String(512), nullable=False)
    job_type = Column(String(50), nullable=False)  # "text" | "structured" | "table" | "batch"
    mode = Column(Enum(ExtractionMode), default=ExtractionMode.auto)
    status = Column(Enum(ProcessingStatus), default=ProcessingStatus.pending)
    model_used = Column(String(128), nullable=True)
    custom_prompt = Column(Text, nullable=True)
    result_text = Column(Text, nullable=True)
    result_json = Column(JSON, nullable=True)
    processing_time_ms = Column(Float, nullable=True)
    error_message = Column(Text, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    completed_at = Column(DateTime, nullable=True)


class APIUsageLog(Base):
    __tablename__ = "api_usage_logs"

    id = Column(Integer, primary_key=True, index=True)
    endpoint = Column(String(256), nullable=False, index=True)
    method = Column(String(10), nullable=False)
    status_code = Column(Integer, nullable=False)
    processing_time_ms = Column(Float, nullable=True)
    client_ip = Column(String(64), nullable=True)
    request_id = Column(String(64), nullable=True, index=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
