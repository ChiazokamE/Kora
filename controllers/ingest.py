from fastapi import APIRouter, HTTPException, UploadFile
from pydantic import BaseModel

from services.document_extraction import (
    InvalidDocument,
    UnsupportedDocument,
    extract_document,
)

router = APIRouter()


class IngestResponse(BaseModel):
    filename: str
    text: str


@router.post("/ingest", response_model=IngestResponse)
def ingest(file: UploadFile):
    filename = file.filename or ""
    try:
        text = extract_document(filename, file.file)
        print(text)
    except UnsupportedDocument as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except InvalidDocument as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return IngestResponse(filename=filename, text=text)
