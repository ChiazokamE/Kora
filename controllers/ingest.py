from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel

from services.document_chunking import (
    create_chunks,
)
from services.document_embedding import create_embeddings
from services.document_extraction import (
    InvalidDocument,
    UnsupportedDocument,
    extract_document,
)

router = APIRouter()


class IngestResponse(BaseModel):
    filename: str
    text: str
    # chunks: list[str]


class IngestError(BaseModel):
    index: int
    filename: str
    status_code: int
    detail: str


class BatchIngestResponse(BaseModel):
    results: list[IngestResponse]
    errors: list[IngestError]


def extract_upload(file: UploadFile) -> dict:
    filename = file.filename or ""
    try:
        text = extract_document(filename, file.file)
        # chunks = create_chunks(text)
    except UnsupportedDocument as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except InvalidDocument as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    # except ChunkingNotConfigured as exc:
    #     raise HTTPException(status_code=503, detail="GROQ_API_KEY is not configured") from exc
    # except ChunkingFailed as exc:
    #     raise HTTPException(status_code=502, detail="Groq chunking failed") from exc
    return IngestResponse(filename=filename, text=text)
    # return { filename: filename, text: text}


@router.post("/ingest", response_model=list | BatchIngestResponse)
def ingest(file: list[UploadFile] = File(...)):

    results = []
    errors = []
    for index, upload in enumerate(file):
        try:
            # results.append(extract_upload(upload))
            results.append({ "filename": upload.filename, "text": extract_upload(upload).text})
        except HTTPException as exc:
            errors.append(
                IngestError(
                    index=index,
                    filename=upload.filename or "",
                    status_code=exc.status_code,
                    detail=str(exc.detail),
                )
            )

    chunks = create_chunks(results)
    create_embeddings(chunks)
    
    return BatchIngestResponse(results=results, errors=errors)
