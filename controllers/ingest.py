from fastapi import APIRouter, File, HTTPException, UploadFile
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


class IngestError(BaseModel):
    index: int
    filename: str
    status_code: int
    detail: str


class BatchIngestResponse(BaseModel):
    results: list[IngestResponse]
    errors: list[IngestError]


def extract_upload(file: UploadFile) -> IngestResponse:
    filename = file.filename or ""
    try:
        text = extract_document(filename, file.file)
        print(text)
    except UnsupportedDocument as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except InvalidDocument as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    return IngestResponse(filename=filename, text=text)


@router.post("/ingest", response_model=IngestResponse | BatchIngestResponse)
def ingest(file: list[UploadFile] = File(...)):
    if len(file) == 1:
        return extract_upload(file[0])

    results = []
    errors = []
    for index, upload in enumerate(file):
        try:
            results.append(extract_upload(upload))
        except HTTPException as exc:
            errors.append(
                IngestError(
                    index=index,
                    filename=upload.filename or "",
                    status_code=exc.status_code,
                    detail=str(exc.detail),
                )
            )
    return BatchIngestResponse(results=results, errors=errors)
