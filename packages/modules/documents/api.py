"""Reserved PDF-processing boundary, explicitly not implemented yet."""

from fastapi import APIRouter, HTTPException

router = APIRouter(tags=["document-processing"])


@router.get("/document-processing/status")
async def status():
    return {"mode": "placeholder", "pdf_processing": False}


@router.post("/documents", status_code=501)
@router.post("/extract", status_code=501)
async def process_pdf():
    raise HTTPException(
        501,
        detail={
            "code": "pdf_processing_not_implemented",
            "message": "PDF processing is a placeholder. Submit normalized JSON to ingestion.",
        },
    )
