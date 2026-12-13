"""Document history and management endpoints."""
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from database import crud
from database.models import ProcessingStatus
from database.session import get_db
from middleware.auth import verify_api_key

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.get("")
def list_documents(
    skip: int = Query(0, ge=0),
    limit: int = Query(20, ge=1, le=100),
    status: str | None = Query(None),
    db: Session = Depends(get_db),
    _: str | None = Depends(verify_api_key),
):
    ps = ProcessingStatus(status) if status else None
    docs, total = crud.list_documents(db, skip=skip, limit=limit, status=ps)
    return {
        "total": total,
        "skip": skip,
        "limit": limit,
        "items": [
            {
                "id": d.id,
                "filename": d.original_filename,
                "file_size_bytes": d.file_size_bytes,
                "page_count": d.page_count,
                "status": d.status,
                "created_at": d.created_at,
                "metadata": d.doc_metadata,
            }
            for d in docs
        ],
    }


@router.get("/{doc_id}")
def get_document(
    doc_id: int,
    db: Session = Depends(get_db),
    _: str | None = Depends(verify_api_key),
):
    doc = crud.get_document(db, doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    jobs, _ = crud.list_jobs(db, document_id=doc_id)
    return {
        "id": doc.id,
        "filename": doc.original_filename,
        "file_size_bytes": doc.file_size_bytes,
        "page_count": doc.page_count,
        "status": doc.status,
        "created_at": doc.created_at,
        "metadata": doc.doc_metadata,
        "extraction_jobs": [
            {
                "id": j.id,
                "job_type": j.job_type,
                "mode": j.mode,
                "status": j.status,
                "model_used": j.model_used,
                "processing_time_ms": j.processing_time_ms,
                "created_at": j.created_at,
                "completed_at": j.completed_at,
            }
            for j in jobs
        ],
    }


@router.delete("/{doc_id}")
def delete_document(
    doc_id: int,
    db: Session = Depends(get_db),
    _: str | None = Depends(verify_api_key),
):
    if not crud.delete_document(db, doc_id):
        raise HTTPException(status_code=404, detail="Document not found")
    return {"message": f"Document {doc_id} and its jobs deleted"}


@router.get("/{doc_id}/jobs")
def list_document_jobs(
    doc_id: int,
    job_type: str | None = Query(None),
    db: Session = Depends(get_db),
    _: str | None = Depends(verify_api_key),
):
    if not crud.get_document(db, doc_id):
        raise HTTPException(status_code=404, detail="Document not found")
    jobs, total = crud.list_jobs(db, document_id=doc_id, job_type=job_type)
    return {"total": total, "items": jobs}


@router.get("/{doc_id}/jobs/{job_id}/result")
def get_job_result(
    doc_id: int,
    job_id: int,
    db: Session = Depends(get_db),
    _: str | None = Depends(verify_api_key),
):
    job = crud.get_job(db, job_id)
    if not job or job.document_id != doc_id:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "job_id": job.id,
        "job_type": job.job_type,
        "status": job.status,
        "model_used": job.model_used,
        "result_text": job.result_text,
        "result_json": job.result_json,
        "processing_time_ms": job.processing_time_ms,
        "error_message": job.error_message,
        "created_at": job.created_at,
        "completed_at": job.completed_at,
    }
