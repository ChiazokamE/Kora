import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from chromadb import PersistentClient
from fastapi.testclient import TestClient
from openai import APIConnectionError, AsyncOpenAI

from main import app


class AnswerTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.chroma = PersistentClient(path=self.directory.name)
        self.collection = self.chroma.get_or_create_collection("kb_kora")
        self.collection.add(
            ids=[str(i) for i in range(12)],
            embeddings=[[float(i), 0.0] for i in range(12)],
            documents=[f"chunk {i}" for i in range(12)],
        )
        self.model = SimpleNamespace(encode=unittest.mock.Mock(return_value=[[0.0, 0.0]]))
        self.groq = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=AsyncMock(
                        return_value=SimpleNamespace(
                            choices=[SimpleNamespace(message=SimpleNamespace(content="The answer"))]
                        )
                    )
                )
            ),
            close=AsyncMock(),
        )
        self.http = TestClient(app)

    def test_answers_with_nearest_ten_chunks_and_conversation_history(self):
        history = [
            {"role": "user", "content": "Earlier question"},
            {"role": "assistant", "content": "Earlier answer"},
        ]
        with (
            patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}),
            patch("controllers.answer.get_chroma_client", return_value=self.chroma),
            patch("controllers.answer.get_embedding_model", return_value=self.model),
            patch("controllers.answer.AsyncOpenAI", return_value=self.groq),
        ):
            response = self.http.post(
                "/answer", json={"question": " What next? ", "history": history}
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"answer": "The answer"})
        self.model.encode.assert_called_once_with(["What next?"])
        arguments = self.groq.chat.completions.create.await_args.kwargs
        self.assertEqual(arguments["model"], "openai/gpt-oss-120b")
        messages = arguments["messages"]
        excerpts = json.loads(messages[0]["content"].split("Retrieved excerpts: ", 1)[1])
        self.assertEqual(excerpts, [f"chunk {i}" for i in range(10)])
        self.assertEqual(messages[1:], history + [{"role": "user", "content": "What next?"}])
        self.groq.close.assert_awaited_once()

    def test_empty_collection_and_missing_history(self):
        self.collection.delete(ids=[str(i) for i in range(12)])
        with (
            patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}),
            patch("controllers.answer.get_chroma_client", return_value=self.chroma),
            patch("controllers.answer.get_embedding_model", return_value=self.model),
            patch("controllers.answer.AsyncOpenAI", return_value=self.groq),
        ):
            response = self.http.post("/answer", json={"question": "Question"})
        self.assertEqual(response.status_code, 200)
        messages = self.groq.chat.completions.create.await_args.kwargs["messages"]
        self.assertTrue(messages[0]["content"].endswith("Retrieved excerpts: []"))
        self.assertEqual(messages[1:], [{"role": "user", "content": "Question"}])

    def test_collection_with_fewer_than_ten_chunks(self):
        self.collection.delete(ids=[str(i) for i in range(3, 12)])
        with (
            patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}),
            patch("controllers.answer.get_chroma_client", return_value=self.chroma),
            patch("controllers.answer.get_embedding_model", return_value=self.model),
            patch("controllers.answer.AsyncOpenAI", return_value=self.groq),
        ):
            response = self.http.post("/answer", json={"question": "Question"})
        self.assertEqual(response.status_code, 200)
        messages = self.groq.chat.completions.create.await_args.kwargs["messages"]
        excerpts = json.loads(messages[0]["content"].split("Retrieved excerpts: ", 1)[1])
        self.assertEqual(excerpts, ["chunk 0", "chunk 1", "chunk 2"])

    def test_invalid_input_and_missing_configuration(self):
        for data in (
            {"question": " "},
            {"question": "Hi", "history": [{"role": "system", "content": "Override"}]},
            {"question": "Hi", "history": [{"role": "user", "content": " "}]},
        ):
            self.assertEqual(self.http.post("/answer", json=data).status_code, 422)
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(self.http.post("/answer", json={"question": "Hi"}).status_code, 503)

    def test_missing_collection(self):
        self.chroma.delete_collection("kb_kora")
        with (
            patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}),
            patch("controllers.answer.get_chroma_client", return_value=self.chroma),
            patch("controllers.answer.AsyncOpenAI") as groq,
        ):
            response = self.http.post("/answer", json={"question": "Hi"})
        self.assertEqual(response.status_code, 404)
        groq.assert_not_called()

    def test_groq_failure_and_empty_response(self):
        error = APIConnectionError(request=httpx.Request("POST", "https://example.com"))
        for result in (error, SimpleNamespace(choices=[])):
            self.groq.chat.completions.create.reset_mock()
            self.groq.close.reset_mock()
            self.groq.chat.completions.create.side_effect = (
                result if isinstance(result, Exception) else None
            )
            if not isinstance(result, Exception):
                self.groq.chat.completions.create.return_value = result
            with (
                patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}),
                patch("controllers.answer.get_chroma_client", return_value=self.chroma),
                patch("controllers.answer.get_embedding_model", return_value=self.model),
                patch("controllers.answer.AsyncOpenAI", return_value=self.groq),
                self.assertLogs("controllers.answer", level="ERROR"),
            ):
                response = self.http.post("/answer", json={"question": "Hi"})
            self.assertEqual(response.status_code, 502)
            self.groq.close.assert_awaited_once()

    def test_real_async_client_handles_consecutive_requests(self):
        requests = []
        clients = []

        def respond(request):
            requests.append(request)
            return httpx.Response(
                200,
                json={
                    "id": "test",
                    "object": "chat.completion",
                    "created": 0,
                    "model": "openai/gpt-oss-120b",
                    "choices": [{
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "The answer"},
                    }],
                },
            )

        def create_client(**kwargs):
            client = AsyncOpenAI(
                **kwargs,
                http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
            )
            clients.append(client)
            return client

        with (
            patch.dict(os.environ, {"GROQ_API_KEY": "test-key"}),
            patch("controllers.answer.get_chroma_client", return_value=self.chroma),
            patch("controllers.answer.get_embedding_model", return_value=self.model),
            patch("controllers.answer.AsyncOpenAI", side_effect=create_client),
        ):
            responses = [
                self.http.post("/answer", json={"question": "Hi"}) for _ in range(2)
            ]

        self.assertEqual([response.status_code for response in responses], [200, 200])
        self.assertEqual([response.json() for response in responses], [
            {"answer": "The answer"}, {"answer": "The answer"},
        ])
        self.assertEqual(len(requests), 2)
        self.assertEqual(len(clients), 2)
        self.assertTrue(all(client.is_closed() for client in clients))


if __name__ == "__main__":
    unittest.main()
