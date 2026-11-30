"""Document upload, listing, deletion, and async ingestion job endpoints."""

from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from app.models.schemas import DocumentInfo, IngestionJobStatus

router = APIRouter(prefix="/api", tags=["documents"])


@router.post("/documents/upload", response_model=IngestionJobStatus)
async def upload_document(request: Request, file: UploadFile = File(...)) -> IngestionJobStatus:
    """Accept a multi-format file and enqueue it for async parsing, chunking, and indexing."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Filename is required")
    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty")
    pipeline = request.app.state.ingestion
    return pipeline.enqueue(file.filename, raw_bytes)


@router.get("/jobs/{job_id}", response_model=IngestionJobStatus)
async def get_job_status(request: Request, job_id: str) -> IngestionJobStatus:
    """Poll the status of an async document ingestion job."""
    job = request.app.state.ingestion.jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@router.get("/documents", response_model=list[DocumentInfo])
async def list_documents(request: Request) -> list[DocumentInfo]:
    """List all indexed documents."""
    return await request.app.state.store.list_documents()


@router.delete("/documents/{document_id}")
async def delete_document(request: Request, document_id: str) -> dict[str, str]:
    """Delete a document and invalidate semantic cache."""
    deleted = await request.app.state.store.delete_document(document_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found")
    await request.app.state.cache.invalidate_all()
    return {"status": "deleted", "document_id": document_id}
