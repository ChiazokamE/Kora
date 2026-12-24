import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
from fastapi.testclient import TestClient
from groq import APIConnectionError

from main import app
from services.document_chunking import (
    ChunkingFailed,
    ChunkingNotConfigured,
    chunk_document,
)


def completion(boundaries):
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content=json.dumps({"end_indices": boundaries})),
            )
        ]
    )


class ChunkingTests(unittest.TestCase):
    def setUp(self):
        self.client = MagicMock()
        client_patch = patch("services.document_chunking.Groq", return_value=self.client)
        env_patch = patch.dict(os.environ, {"GROQ_API_KEY": "test-key"})
        client_patch.start()
        env_patch.start()
        self.addCleanup(client_patch.stop)
        self.addCleanup(env_patch.stop)

    def test_uses_model_boundaries_and_preserves_original_with_overlap(self):
        self.client.chat.completions.create.return_value = completion([3, 7, 10])
        text = "".join(str(i) * 250 for i in range(10))

        chunks = chunk_document(text)

        self.assertEqual(chunks, [text[:750], text[650:1750], text[1650:]])
        request = self.client.chat.completions.create.call_args.kwargs
        self.assertEqual(request["model"], "openai/gpt-oss-20b")
        self.assertEqual(request["response_format"]["type"], "json_schema")
        self.client.close.assert_called_once()

    def test_large_documents_keep_all_text_across_windows(self):
        def respond(**kwargs):
            segments = json.loads(kwargs["messages"][1]["content"])
            count = len(segments)
            return completion(list(range(4, count, 4)) + [count])

        self.client.chat.completions.create.side_effect = respond
        text = "é" * 9250
        chunks = chunk_document(text)

        self.assertEqual(chunks[0] + "".join(chunk[100:] for chunk in chunks[1:]), text)
        self.assertTrue(all(len(chunk) <= 1400 for chunk in chunks))
        self.assertEqual(self.client.chat.completions.create.call_count, 3)
        self.client.close.assert_called_once()

    def test_invalid_boundaries_retry_then_fail(self):
        self.client.chat.completions.create.return_value = completion([1])
        with self.assertLogs("services.document_chunking", level="ERROR"):
            with self.assertRaises(ChunkingFailed):
                chunk_document("x" * 1000)
        self.assertEqual(self.client.chat.completions.create.call_count, 2)
        self.client.close.assert_called_once()

    def test_retry_after_invalid_output(self):
        self.client.chat.completions.create.side_effect = [
            completion([2, 1, 4]),
            completion([4]),
        ]
        self.assertEqual(chunk_document("x" * 1000), ["x" * 1000])
        self.assertEqual(self.client.chat.completions.create.call_count, 2)

    def test_oversized_boundary_is_rejected(self):
        self.client.chat.completions.create.side_effect = [
            completion([8]),
            completion([4, 8]),
        ]
        chunks = chunk_document("x" * 2000)
        self.assertEqual([len(chunk) for chunk in chunks], [1000, 1100])
        self.assertEqual(self.client.chat.completions.create.call_count, 2)

    def test_upload_to_real_chunking_service_with_mocked_groq(self):
        self.client.chat.completions.create.return_value = completion([4, 8])
        text = "x" * 2000
        with patch("builtins.print"):
            response = TestClient(app).post(
                "/ingest", files={"file": ("notes.md", text.encode())}
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"filename": "notes.md", "text": text, "chunks": [text[:1000], text[900:]]},
        )
        self.client.chat.completions.create.assert_called_once()

    def test_groq_failure_is_reported_and_client_closed(self):
        self.client.chat.completions.create.side_effect = APIConnectionError(
            request=httpx.Request("POST", "https://example.com")
        )
        with self.assertLogs("services.document_chunking", level="ERROR"):
            with self.assertRaises(ChunkingFailed):
                chunk_document("document")
        self.client.close.assert_called_once()

    def test_missing_api_key(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(ChunkingNotConfigured):
                chunk_document("document")
        self.client.chat.completions.create.assert_not_called()


if __name__ == "__main__":
    unittest.main()
