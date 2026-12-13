from datetime import datetime, timezone
from typing import Optional
from sqlalchemy.orm import Session
from sqlalchemy import func
from database.models import Document, ExtractionJob, APIUsageLog, ProcessingStatus


# --- Documents ---

def create_document(
    db: Session,
    filename: str,
    original_filename: str,
    file_size_bytes: int,
) -> Document:
    doc = Document(
        filename=filename,
        original_filename=original_filename,
        file_size_bytes=file_size_bytes,
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)
    return doc


def update_document(
    db: Session,
    doc_id: int,
    *,
    page_count: Optional[int] = None,
    status: Optional[ProcessingStatus] = None,
    doc_metadata: Optional[dict] = None,
    error_message: Optional[str] = None,
) -> Optional[Document]:
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        return None
    if page_count is not None:
        doc.page_count = page_count
    if status is not None:
        doc.status = status
    if doc_metadata is not None:
        doc.doc_metadata = doc_metadata
    if error_message is not None:
        doc.error_message = error_message
    doc.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(doc)
    return doc


def get_document(db: Session, doc_id: int) -> Optional[Document]:
    return db.query(Document).filter(Document.id == doc_id).first()


def list_documents(
    db: Session,
    skip: int = 0,
    limit: int = 50,
    status: Optional[ProcessingStatus] = None,
) -> tuple[list[Document], int]:
    query = db.query(Document)
    if status:
        query = query.filter(Document.status == status)
    total = query.count()
    items = query.order_by(Document.created_at.desc()).offset(skip).limit(limit).all()
    return items, total


def delete_document(db: Session, doc_id: int) -> bool:
    doc = db.query(Document).filter(Document.id == doc_id).first()
    if not doc:
        return False
    db.query(ExtractionJob).filter(ExtractionJob.document_id == doc_id).delete()
    db.delete(doc)
    db.commit()
    return True


# --- Extraction Jobs ---

def create_job(
    db: Session,
    document_id: int,
    filename: str,
    job_type: str,
    mode: str = "auto",
    custom_prompt: Optional[str] = None,
) -> ExtractionJob:
    job = ExtractionJob(
        document_id=document_id,
        filename=filename,
        job_type=job_type,
        mode=mode,
        custom_prompt=custom_prompt,
        status=ProcessingStatus.processing,
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    return job


def complete_job(
    db: Session,
    job_id: int,
    *,
    model_used: str = "",
    result_text: Optional[str] = None,
    result_json: Optional[dict] = None,
    processing_time_ms: Optional[float] = None,
    error_message: Optional[str] = None,
) -> Optional[ExtractionJob]:
    job = db.query(ExtractionJob).filter(ExtractionJob.id == job_id).first()
    if not job:
        return None
    job.status = ProcessingStatus.failed if error_message else ProcessingStatus.completed
    job.model_used = model_used
    job.result_text = result_text
    job.result_json = result_json
    job.processing_time_ms = processing_time_ms
    job.error_message = error_message
    job.completed_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(job)
    return job


def list_jobs(
    db: Session,
    document_id: Optional[int] = None,
    job_type: Optional[str] = None,
    skip: int = 0,
    limit: int = 50,
) -> tuple[list[ExtractionJob], int]:
    query = db.query(ExtractionJob)
    if document_id is not None:
        query = query.filter(ExtractionJob.document_id == document_id)
    if job_type:
        query = query.filter(ExtractionJob.job_type == job_type)
    total = query.count()
    items = query.order_by(ExtractionJob.created_at.desc()).offset(skip).limit(limit).all()
    return items, total


def get_job(db: Session, job_id: int) -> Optional[ExtractionJob]:
    return db.query(ExtractionJob).filter(ExtractionJob.id == job_id).first()


# --- Usage Logs ---

def log_request(
    db: Session,
    endpoint: str,
    method: str,
    status_code: int,
    processing_time_ms: float,
    client_ip: str = "",
    request_id: str = "",
) -> None:
    log = APIUsageLog(
        endpoint=endpoint,
        method=method,
        status_code=status_code,
        processing_time_ms=processing_time_ms,
        client_ip=client_ip,
        request_id=request_id,
    )
    db.add(log)
    db.commit()


def get_usage_stats(db: Session) -> dict:
    total_requests = db.query(func.count(APIUsageLog.id)).scalar()
    total_docs = db.query(func.count(Document.id)).scalar()
    total_jobs = db.query(func.count(ExtractionJob.id)).scalar()
    success_jobs = db.query(func.count(ExtractionJob.id)).filter(
        ExtractionJob.status == ProcessingStatus.completed
    ).scalar()
    avg_processing = db.query(func.avg(ExtractionJob.processing_time_ms)).scalar()
    return {
        "total_api_requests": total_requests,
        "total_documents_processed": total_docs,
        "total_extraction_jobs": total_jobs,
        "successful_jobs": success_jobs,
        "avg_processing_time_ms": round(avg_processing or 0, 2),
    }
