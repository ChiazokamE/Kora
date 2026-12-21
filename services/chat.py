import logging
import os
from collections.abc import AsyncIterator

from groq import APIError, AsyncGroq, AsyncStream
from groq.types.chat import ChatCompletionChunk

logger = logging.getLogger(__name__)


class GroqNotConfigured(Exception):
    pass


class GroqRequestFailed(Exception):
    pass


async def start_chat_stream(prompt: str) -> AsyncIterator[str]:
    api_key =os.getenv('GROQ_API_KEY')
    if not api_key:
        raise GroqNotConfigured

    client = AsyncGroq(api_key=api_key)
    stream = None
    try:
        stream = await client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model="openai/gpt-oss-120b",
            stream=True,
        )
    except APIError as exc:
        logger.exception("Failed to start Groq completion")
        raise GroqRequestFailed from exc
    finally:
        if stream is None:
            await client.close()

    return generate(stream, client)


async def generate(
    stream: AsyncStream[ChatCompletionChunk], client: AsyncGroq
) -> AsyncIterator[str]:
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
