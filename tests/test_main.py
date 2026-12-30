import asyncio
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from fastapi.testclient import TestClient
from groq import APIConnectionError

from controllers.chat import PromptRequest, chat
from main import app


class FakeStream:
    def __init__(self, chunks):
        self.chunks = chunks
        self.close = AsyncMock()

    def __aiter__(self):
        async def chunks():
            for chunk in self.chunks:
                if isinstance(chunk, Exception):
                    raise chunk
                yield chunk

        return chunks()


def chunk(content):
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=content))]
    )


class ChatTests(unittest.TestCase):
    def setUp(self):
        self.http = TestClient(app)

    def test_streams_groq_text_and_closes_resources(self):
        stream = FakeStream([chunk("Hello"), chunk(None), chunk(" world")])
        groq_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=AsyncMock(return_value=stream))
            ),
            close=AsyncMock(),
        )
        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}), patch(
            "services.chat.AsyncGroq", return_value=groq_client
        ):
            response = self.http.post("/chat", json={"prompt": "Hi"})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "text/plain; charset=utf-8")
        self.assertEqual(response.text, "Hello world")
        groq_client.chat.completions.create.assert_awaited_once_with(
            messages=[{"role": "user", "content": "Hi"}],
            model="openai/gpt-oss-20b",
            stream=True,
        )
        stream.close.assert_awaited_once()
        groq_client.close.assert_awaited_once()

    def test_rejects_empty_prompt(self):
        response = self.http.post("/chat", json={"prompt": "   "})
        self.assertEqual(response.status_code, 422)

    def test_missing_api_key(self):
        with patch.dict(os.environ, {}, clear=True):
            response = self.http.post("/chat", json={"prompt": "Hi"})
        self.assertEqual(response.status_code, 503)

    def test_upstream_failure_before_stream(self):
        error = APIConnectionError(request=httpx.Request("POST", "https://example.com"))
        groq_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=AsyncMock(side_effect=error))
            ),
            close=AsyncMock(),
        )
        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}), patch(
            "services.chat.AsyncGroq", return_value=groq_client
        ), self.assertLogs("services.chat", level="ERROR"):
            response = self.http.post("/chat", json={"prompt": "Hi"})
        self.assertEqual(response.status_code, 502)
        groq_client.close.assert_awaited_once()

    def test_disconnect_closes_partially_consumed_stream(self):
        stream = FakeStream([chunk("First"), chunk("Second")])
        groq_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=AsyncMock(return_value=stream))
            ),
            close=AsyncMock(),
        )

        async def consume_one_chunk():
            response = await chat(PromptRequest(prompt="Hi"))
            self.assertEqual(await anext(response.body_iterator), "First")
            await response.body_iterator.aclose()

        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}), patch(
            "services.chat.AsyncGroq", return_value=groq_client
        ):
            asyncio.run(consume_one_chunk())
        stream.close.assert_awaited_once()
        groq_client.close.assert_awaited_once()

    def test_upstream_failure_during_stream_is_not_hidden(self):
        error = APIConnectionError(request=httpx.Request("POST", "https://example.com"))
        stream = FakeStream([chunk("First"), error])
        groq_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(create=AsyncMock(return_value=stream))
            ),
            close=AsyncMock(),
        )

        async def consume_stream():
            response = await chat(PromptRequest(prompt="Hi"))
            self.assertEqual(await anext(response.body_iterator), "First")
            with self.assertRaises(APIConnectionError):
                await anext(response.body_iterator)

        with patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}), patch(
            "services.chat.AsyncGroq", return_value=groq_client
        ), self.assertLogs("services.chat", level="ERROR"):
            asyncio.run(consume_stream())
        stream.close.assert_awaited_once()
        groq_client.close.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()
