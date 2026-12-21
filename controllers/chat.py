from typing import Annotated

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, StringConstraints

from services.chat import GroqNotConfigured, GroqRequestFailed, start_chat_stream

router = APIRouter()


class PromptRequest(BaseModel):
    prompt: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


@router.post("/chat")
async def chat(request: PromptRequest):
    try:
        stream = await start_chat_stream(request.prompt)
    except GroqNotConfigured as exc:
        raise HTTPException(status_code=503, detail="GROQ_API_KEY is not configured") from exc
    except GroqRequestFailed as exc:
        raise HTTPException(status_code=502, detail="Groq request failed") from exc

    return StreamingResponse(stream, media_type="text/plain")
