import logging
import os
from typing import Annotated

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from groq import APIError, AsyncGroq
from pydantic import BaseModel, StringConstraints

app = FastAPI()
logger = logging.getLogger(__name__)


@app.get("/")
def main():
    return {"message": "Hello World"}


class PromptRequest(BaseModel):
    prompt: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

async def generate(stream, client):
        try:
            async for chunk in stream:
                if chunk.choices:
                    content = chunk.choices[0].delta.content
                    if content:
                        yield content
        except APIError:
            logger.exception("Groq completion stream failed")
            raise
        finally:
            try:
                await stream.close()
            finally:
                await client.close()

@app.post("/chat")
async def chat(request: PromptRequest):
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise HTTPException(status_code=503, detail="GROQ_API_KEY is not configured")

    client = AsyncGroq(api_key=api_key)
    stream = None
    try:
        stream = await client.chat.completions.create(
            messages=[{"role": "user", "content": request.prompt}],
            model="openai/gpt-oss-20b",
            stream=True,
        )
    except APIError as exc:
        logger.exception("Failed to start Groq completion")
        raise HTTPException(status_code=502, detail="Groq request failed") from exc
    finally:
        if stream is None:
            await client.close()

    return StreamingResponse(generate(stream, client), media_type="text/plain")
